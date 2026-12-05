"""Step 5 - Apply POLICY.md.

Combines steps 2-4 and walks the policy rules in order; the first rule that matches decides.
Every rule has two thresholds:
  AUTO   - score this high: act automatically
  REVIEW - score between REVIEW and AUTO: a person checks it (step 7 makes the review sheets)
Images matching no rule are kept.

Output: output/decisions.csv (one row per image) and a printed summary.
"""
from collections import Counter

from common import ROOMS, read_csv, write_csv

#               rule,  category,       score column(s),                        AUTO, REVIEW, action
CONTENT_RULES = [
    ("R1", "not_a_photo", ["floor_plan", "illustration", "advert_text"],     0.60, 0.30, "remove"),
    ("R3", "not_a_home",  ["commercial", "outdoor"],                          0.70, 0.40, "remove"),
    ("R4", "close_up",    ["product"],                                        0.60, 0.30, "remove"),
]
WATERMARK_AUTO, WATERMARK_REVIEW = 0.97, 0.90
PERSON_AUTO_AREA, PERSON_REVIEW_AREA = 0.05, 0.01      # fraction of the image covered by the biggest person
# Share of 'room' probability on another room. Never automatic: in review ~half of the flags were
# open-plan spaces (living + kitchen + dining in one shot), which the policy says keep their folder.
WRONG_FOLDER_AUTO, WRONG_FOLDER_REVIEW = 1.01, 0.90
EMPTY_ROOM_MIN = 0.40
RENDER_MIN = 0.40
BW_MAX_SATURATION = 0.01   # true greyscale scores 0.0; bright white rooms score ~0.05, so 0.06 was wrong

inventory = read_csv("inventory.csv")
clip = {r["image_id"]: r for r in read_csv("clip_scores.csv")}
people = {r["image_id"]: r for r in read_csv("people.csv")}
dups = {r["image_id"]: r for r in read_csv("duplicates.csv")}


def band(score, auto, review):
    return "auto" if score >= auto else "review" if score >= review else None


def decide(image_id, folder):
    """Return (rule, category, action, decided_by, score, note). First match wins."""
    c, p = clip[image_id], people[image_id]
    score = lambda cols: sum(float(c[k]) for k in cols)

    # R1 not a photo
    rule, cat, cols, auto, review, action = CONTENT_RULES[0]
    if b := band(score(cols), auto, review):
        return rule, cat, action, b, score(cols), c["top_category"]

    # R2 people (privacy) - before anything else that might keep the image
    area = float(p["largest_person_area"])
    if b := band(area, PERSON_AUTO_AREA, PERSON_REVIEW_AREA):
        return "R2", "people", "quarantine", b, area, f"{p['people']} person(s)"

    # R3 not a home, R4 close-up
    for rule, cat, cols, auto, review, action in CONTENT_RULES[1:]:
        if b := band(score(cols), auto, review):
            return rule, cat, action, b, score(cols), c["top_category"]

    # R5 watermark
    if b := band(float(c["watermark"]), WATERMARK_AUTO, WATERMARK_REVIEW):
        return "R5", "watermark", "remove", b, float(c["watermark"]), ""

    # R6 duplicate (only the non-keepers are dropped)
    d = dups.get(image_id)
    if d and d["is_keeper"] == "False":
        return "R6", "duplicate", "drop_copy", "auto", 1.0, f"group {d['dup_group']}"

    # R7 wrong folder: which room does CLIP think this is, among the five rooms only?
    room_probs = {r: float(c[r]) for r in ROOMS}
    best = max(room_probs, key=room_probs.get)
    share = room_probs[best] / (sum(room_probs.values()) or 1)   # all ~0 => not a room photo; skip
    if best != folder and (b := band(share, WRONG_FOLDER_AUTO, WRONG_FOLDER_REVIEW)):
        return "R7", "wrong_folder", "relabel", b, share, f"{folder} -> {best}"

    # K1-K3 keep, with tags
    if float(c["empty_room"]) >= EMPTY_ROOM_MIN:
        return "K1", "empty_room", "keep_negative", "auto", float(c["empty_room"]), ""
    if float(c["render"]) >= RENDER_MIN:
        return "K2", "render", "keep_tagged", "auto", float(c["render"]), ""
    if float(c["saturation"]) <= BW_MAX_SATURATION:
        return "K3", "black_and_white", "keep_tagged", "auto", float(c["saturation"]), ""

    return "", "ok", "keep", "auto", 0.0, ""


rows = []
for r in inventory:
    rule, cat, action, by, score, note = decide(r["image_id"], r["folder"])
    rows.append({"image_id": r["image_id"], "folder": r["folder"], "rule": rule, "category": cat,
                 "action": action, "decided_by": by, "score": round(score, 3), "note": note})
write_csv("decisions.csv", rows)

# Summary
print("\nby category and how it was decided:")
for (cat, by), n in sorted(Counter((r["category"], r["decided_by"]) for r in rows).items()):
    print(f"  {cat:16s} {by:7s} {n:5d}")
print("\nby action:", dict(Counter(r["action"] for r in rows)))
