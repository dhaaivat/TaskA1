"""Shared helpers used by every step.

Images are read from the extracted dataset folder, one level up: ../Images/<Room>/<file>.jpg
An image id is its path inside that folder, e.g. 'Bedroom/5109.jpg' - the folder is the room label.
"""
import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT.parent / "Images"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

ROOMS = ["Bathroom", "Bedroom", "Dining Room", "Kitchen", "Living Room"]


def image_ids():
    """Every .jpg one folder deep, as 'Room/file.jpg', sorted so every run sees the same order."""
    return sorted(p.relative_to(IMAGES).as_posix() for p in IMAGES.glob("*/*.jpg"))


def read_bytes(image_id):
    return (IMAGES / image_id).read_bytes()


def load_image(image_id, max_side=None):
    """Open as RGB. max_side lets the JPEG decoder skip detail we don't need: much faster."""
    im = Image.open(IMAGES / image_id)
    if max_side:
        im.draft("RGB", (max_side, max_side))
    return im.convert("RGB")


def room_of(image_id):
    return image_id.split("/")[0]


def write_csv(name, rows):
    path = OUT / name
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def read_csv(name):
    with open(OUT / name) as f:
        return list(csv.DictReader(f))
