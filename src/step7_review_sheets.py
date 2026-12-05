"""Step 7 - Contact sheets for human review and for the audit.

  review_<category>_<auto|review>.jpg : what the pipeline flagged, highest score first
  audit_kept_sample_<page>.jpg        : AUDIT_SIZE random KEPT images (seeded). A person marks the bad
                                        ones; that rate estimates how many bad images we missed.

Output: output/sheets/*.jpg and output/audit_sample.csv
"""
import random
from collections import defaultdict

from PIL import Image, ImageDraw

from common import OUT, load_image, read_csv, write_csv

THUMB, COLS, MAX_PER_SHEET = 220, 8, 64
AUDIT_SIZE, SEED = 150, 42
SHEETS = OUT / "sheets"
SHEETS.mkdir(exist_ok=True)


def contact_sheet(items, path):
    """items: list of (image_id, caption)."""
    rows = (len(items) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * THUMB, rows * (THUMB + 28)), "white")
    draw = ImageDraw.Draw(sheet)
    for n, (image_id, caption) in enumerate(items):
        im = load_image(image_id, max_side=THUMB * 2)
        im.thumbnail((THUMB, THUMB))
        x, y = (n % COLS) * THUMB, (n // COLS) * (THUMB + 28)
        sheet.paste(im, (x, y))
        draw.text((x + 2, y + THUMB + 1), f"{n}. {image_id}", fill="black")
        draw.text((x + 2, y + THUMB + 13), caption, fill="black")
    sheet.save(path, quality=80)


decisions = read_csv("decisions.csv")

# 1. one sheet per flagged category and decision band
flagged = defaultdict(list)
for r in decisions:
    if r["category"] != "ok":
        flagged[(r["category"], r["decided_by"])].append(r)
for (category, by), rows in sorted(flagged.items()):
    rows.sort(key=lambda r: -float(r["score"]))
    contact_sheet([(r["image_id"], f"{r['score']} {r['note']}"[:34]) for r in rows[:MAX_PER_SHEET]],
                  SHEETS / f"review_{category}_{by}.jpg")
    print(f"review_{category}_{by}.jpg  ({min(len(rows), MAX_PER_SHEET)} of {len(rows)})")

# 2. random audit of what we KEPT
kept = [r for r in decisions if r["action"].startswith("keep")]
sample = random.Random(SEED).sample(kept, AUDIT_SIZE)
for page in range(0, AUDIT_SIZE, 50):
    contact_sheet([(r["image_id"], f"#{page + n} {r['category']}") for n, r in enumerate(sample[page:page + 50])],
                  SHEETS / f"audit_kept_sample_{page // 50 + 1}.jpg")
if (OUT / "audit_sample.csv").exists():
    print("audit_sample.csv already exists - not overwriting human verdicts")
else:
    write_csv("audit_sample.csv", [{"n": n, "image_id": r["image_id"], "folder": r["folder"],
                                    "human_verdict": "", "rule": "", "note": ""} for n, r in enumerate(sample)])
