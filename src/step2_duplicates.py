"""Step 2 - Duplicates.

Two images are copies if
  (a) their md5 is identical (same bytes), or
  (b) their perceptual hashes differ in <= PHASH_MAX_DIST of 64 bits.

PHASH_MAX_DIST = 6 was chosen by eye: at <= 6 every pair we inspected was the same picture;
at 12 most pairs were different rooms that just share a layout.

Note: file names are NOT used. In this dataset '1234_00042_mod.jpg' is a different photo
from '1234.jpg', and 943 file names repeat across folders as unrelated photos.

Keeper rule inside a group: largest resolution, then largest file, then name (deterministic).
Output: output/duplicates.csv (only images that belong to a duplicate group)
"""
import imagehash

from common import read_csv, write_csv

PHASH_MAX_DIST = 6

rows = read_csv("inventory.csv")
hashes = [imagehash.hex_to_hash(r["phash"]) for r in rows]

# Union-find: link every pair of copies, then each root = one group.
parent = list(range(len(rows)))

def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i

for i in range(len(rows)):
    for j in range(i + 1, len(rows)):
        same_bytes = rows[i]["md5"] == rows[j]["md5"]
        looks_same = hashes[i] - hashes[j] <= PHASH_MAX_DIST
        if same_bytes or looks_same:
            parent[find(i)] = find(j)

groups = {}
for i in range(len(rows)):
    groups.setdefault(find(i), []).append(rows[i])
groups = [g for g in groups.values() if len(g) > 1]

out = []
for n, group in enumerate(groups):
    keeper = max(group, key=lambda r: (int(r["width"]) * int(r["height"]), int(r["bytes"]), r["image_id"]))
    folders = {r["folder"] for r in group}
    for r in group:
        out.append({
            "image_id": r["image_id"],
            "dup_group": n,
            "is_keeper": r is keeper,
            "group_size": len(group),
            "conflicting_folders": len(folders) > 1,   # same picture filed under two rooms
        })

print(f"{len(groups)} duplicate groups, {len(out) - len(groups)} redundant copies to drop")
write_csv("duplicates.csv", out)
