"""Step 3 - CLIP zero-shot scores.

CLIP scores how well an image matches a text description. We describe each policy category
in plain English and ask CLIP which description fits each image best (softmax over categories).

Also computed here, because we already decode every image:
  - watermark score : "stock photo with watermark" vs "clean photo" (2-way)
  - saturation      : mean colour saturation; ~0 means black-and-white
  - embedding       : CLIP image vector, used in step 6 to group photos of the same room

Output: output/clip_scores.csv, output/embeddings.npy (+ embedding_ids.txt)
"""
import numpy as np
import open_clip
import torch

from common import OUT, image_ids, load_image, write_csv

MODEL, WEIGHTS = "ViT-B-32", "laion2b_s34b_b79k"

# Each category = a few phrasings, averaged. The five room categories are "good" content.
CATEGORIES = {
    "Bathroom":    ["a photo of a bathroom in a home"],
    "Bedroom":     ["a photo of a bedroom in a home"],
    "Dining Room": ["a photo of a dining room in a home"],
    "Kitchen":     ["a photo of a kitchen in a home"],
    "Living Room": ["a photo of a living room in a home"],
    "floor_plan":   ["a floor plan", "an architectural blueprint drawing"],
    "illustration": ["a cartoon illustration", "a black and white line drawing", "a seamless decorative pattern"],
    "render":       ["a 3D rendering of an interior", "a computer generated image of a room"],
    "advert_text":  ["an advertisement with text and prices", "a collage of several photos", "a magazine page with text"],
    "product":      ["a close-up product photo of a single object", "a close-up of a drawer or appliance"],
    "commercial":   ["a restaurant", "a hotel lobby", "an office", "a public restroom",
                     "the interior of a yacht", "a banquet hall", "a commercial kitchen", "a shop"],
    "empty_room":   ["an empty room with no furniture"],
    "outdoor":      ["an outdoor photo of a garden or a building exterior"],
}
WATERMARK = ["a stock photo with a watermark across it", "a clean photo without any watermark"]

device = "mps" if torch.backends.mps.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=WEIGHTS, device=device)
tokenizer = open_clip.get_tokenizer(MODEL)
model.eval()


@torch.no_grad()
def embed_texts(texts):
    t = model.encode_text(tokenizer(texts).to(device))
    return t / t.norm(dim=-1, keepdim=True)


@torch.no_grad()
def category_matrix(prompt_lists):
    """One unit vector per category = mean of its prompt vectors."""
    vecs = torch.stack([embed_texts(p).mean(0) for p in prompt_lists])
    return vecs / vecs.norm(dim=-1, keepdim=True)


names = list(CATEGORIES)
cat_vecs = category_matrix(CATEGORIES.values())
wm_vecs = embed_texts(WATERMARK)

ids = image_ids()
rows, embeddings = [], []
BATCH = 64
for start in range(0, len(ids), BATCH):
    batch_ids = ids[start:start + BATCH]
    images = [load_image(i, max_side=448) for i in batch_ids]

    with torch.no_grad():
        x = torch.stack([preprocess(im) for im in images]).to(device)
        emb = model.encode_image(x)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        probs = (100 * emb @ cat_vecs.T).softmax(-1).cpu().numpy()
        wm = (100 * emb @ wm_vecs.T).softmax(-1)[:, 0].cpu().numpy()

    embeddings.append(emb.cpu().numpy())
    for image_id, im, p, w in zip(batch_ids, images, probs, wm):
        saturation = np.asarray(im.convert("HSV").resize((64, 64)))[..., 1].mean() / 255
        row = {"image_id": image_id, "top_category": names[p.argmax()], "top_prob": round(float(p.max()), 3)}
        row.update({n: round(float(v), 3) for n, v in zip(names, p)})
        row["watermark"] = round(float(w), 3)
        row["saturation"] = round(float(saturation), 3)
        rows.append(row)
    print(f"{start + len(batch_ids)}/{len(ids)}")

np.save(OUT / "embeddings.npy", np.concatenate(embeddings))
(OUT / "embedding_ids.txt").write_text("\n".join(ids))
write_csv("clip_scores.csv", rows)
