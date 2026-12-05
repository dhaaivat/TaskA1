"""Step 1 - Inventory.

One row per image: folder label, file size, resolution, and two fingerprints:
  - md5   : identical bytes          -> exact duplicate
  - phash : perceptual hash (64 bit) -> visually near-identical copy (resized, recoloured, re-encoded)

Output: output/inventory.csv
"""
import hashlib
import io

import imagehash
from PIL import Image

from common import image_ids, read_bytes, room_of, write_csv

rows = []
for i, image_id in enumerate(image_ids()):
    data = read_bytes(image_id)
    img = Image.open(io.BytesIO(data))
    width, height = img.size          # original resolution
    img.draft("RGB", (512, 512))      # phash only needs a small image: decode fast
    rows.append({
        "image_id": image_id,
        "folder": room_of(image_id),
        "bytes": len(data),
        "width": width,
        "height": height,
        "md5": hashlib.md5(data).hexdigest(),
        "phash": str(imagehash.phash(img.convert("RGB"))),
    })
    if i % 1000 == 0:
        print(f"{i} images...")

write_csv("inventory.csv", rows)
