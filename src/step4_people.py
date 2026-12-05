"""Step 4 - People (privacy).

A COCO-pretrained YOLO detector finds 'person' boxes. We record how many people and how
large the biggest one is (as a fraction of the image). Tiny figures are usually in a painting,
on a TV, or far away - those go to human review rather than straight to removal (see policy).

Output: output/people.csv
"""
from ultralytics import YOLO

from common import image_ids, load_image, write_csv

PERSON = 0            # COCO class id
MIN_CONFIDENCE = 0.5

model = YOLO("yolov8s.pt")
ids = image_ids()
rows = []
BATCH = 32
for start in range(0, len(ids), BATCH):
    batch_ids = ids[start:start + BATCH]
    images = [load_image(i, max_side=1280) for i in batch_ids]
    results = model.predict(images, classes=[PERSON], conf=MIN_CONFIDENCE, verbose=False, device="mps")
    for image_id, im, res in zip(batch_ids, images, results):
        areas = [float((x2 - x1) * (y2 - y1)) / (im.width * im.height) for x1, y1, x2, y2 in res.boxes.xyxy.tolist()]
        rows.append({
            "image_id": image_id,
            "people": len(areas),
            "largest_person_area": round(max(areas, default=0.0), 4),
            "max_confidence": round(max(res.boxes.conf.tolist(), default=0.0), 3),
        })
    print(f"{start + len(batch_ids)}/{len(ids)}")

write_csv("people.csv", rows)
