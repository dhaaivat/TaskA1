"""Step 6 - Group near-identical scenes, then split by group.

Two kept images go in the same group if their CLIP embeddings are very similar (cosine >=
SAME_SCENE_SIM): the same room photographed from a slightly different angle, or a lightly edited copy.
A whole group always lands in ONE split, so the test set never contains a room the model trained on.

Split is deterministic: a group's split comes from a hash of its first image id, so re-running
gives the same answer and new images don't reshuffle old ones.

Output: output/split.csv (kept images only)
"""
import hashlib
from collections import Counter

import numpy as np

from common import OUT, read_csv, write_csv

SAME_SCENE_SIM = 0.90   # 0.93 missed same-room pairs (e.g. Bathroom/1877 + 8386 at 0.916). Over-grouping is cheap, leaks are not.
SPLITS = [("train", 0.70), ("val", 0.15), ("test", 0.15)]
KEEP = {"keep", "keep_negative", "keep_tagged", "relabel"}

decisions = [r for r in read_csv("decisions.csv") if r["action"] in KEEP]
ids = (OUT / "embedding_ids.txt").read_text().split("\n")
emb = np.load(OUT / "embeddings.npy")
row_of = {image_id: n for n, image_id in enumerate(ids)}
E = emb[[row_of[r["image_id"]] for r in decisions]]

# Union-find over all pairs above the similarity threshold
sim = E @ E.T
parent = list(range(len(decisions)))

def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i

for i, j in zip(*np.where(np.triu(sim, k=1) >= SAME_SCENE_SIM)):
    parent[find(i)] = find(j)


def split_for(group_key):
    x = int(hashlib.md5(group_key.encode()).hexdigest(), 16) % 1000 / 1000
    cumulative = 0
    for name, share in SPLITS:
        cumulative += share
        if x < cumulative:
            return name
    return SPLITS[-1][0]


members = {}
for i, r in enumerate(decisions):
    members.setdefault(find(i), []).append(r["image_id"])

rows = []
for i, r in enumerate(decisions):
    group = sorted(members[find(i)])
    # Relabels are review-only (step 5), so until a person confirms one, the folder label stands.
    rows.append({"image_id": r["image_id"], "room": r["folder"], "group_id": group[0],
                 "group_size": len(group), "split": split_for(group[0]), "tag": r["category"]})
write_csv("split.csv", rows)

multi = [g for g in members.values() if len(g) > 1]
print(f"{len(multi)} multi-image groups covering {sum(map(len, multi))} images")
print("split sizes:", dict(Counter(r["split"] for r in rows)))
