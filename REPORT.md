# A1 — Dataset Triage

**TL;DR.** Of 5,803 images, the pipeline removes, quarantines or drops **383 (6.6%)**: 238 automatically
and 145 sent for a person to check. It also tags 512 more for special handling (renders, black-and-white
photos, empty rooms) and sends 97 suspected wrong-folder images for review.

A random audit of 150 kept images puts the remaining bad images at **2.7% (95% CI 1.0–6.7%), about 140
images**. Counting borderline cases as bad, that rises to 5.3%. Most of the misses are watermarks and
commercial spaces.

I did **not** train the baseline (step 5) or run the before/after cleaning comparison (step 6) due to
time limitations. Section 6 describes exactly what I would run.

Code: `src/step1…step8` (one step per file). Rules: [POLICY.md](POLICY.md). Outputs: `output/`.

---

## 1. What the dataset actually is

Before writing any rules, I profiled the whole set:

- **5,803 JPEGs**, in folders Living Room 2,184 / Kitchen 1,472 / Bathroom 1,128 / Bedroom 525 / Dining 494.
  The folder (room type) is the only label. There are no boxes.
- **No file is technically broken.** None is corrupt or truncated, and the smallest side is 768 px. Every
  problem is about *content*, not the file.
- **The images are scraped from the web, not taken by customers.** They are mostly professional, staged,
  wide-angle real-estate and interior-design photos, mixed with stock photography, adverts and floor plans.
  This is the largest risk in the set, and cleaning cannot fix it (§7).
- **File names are traps.** 350 files named `1234_000NN_mod.jpg` sit next to a `1234.jpg`, which suggests
  an edited copy. I checked: every pair is two *different* photos. Separately, 943 file names repeat across
  room folders, again as unrelated photos. So duplicate detection uses pixels only.

## 2. The policy

The full table is in [POLICY.md](POLICY.md). In short, an image is suitable when it is a **real
photograph of the inside of a residential room**, shows enough of the room to see furniture in context,
is not a copy of another kept image, and shows no identifiable person.

The rules are ordered and **the first match decides**, so two people applying them reach the same result:

| Rule | Category | Action |
|---|---|---|
| R1 | Not a photo (plan, drawing, pattern, advert, collage) | Remove |
| R2 | Identifiable person | Quarantine (blur or hold out) |
| R3 | Not a home (restaurant, lobby, office, shop, vehicle, exterior) | Remove |
| R4 | Close-up with no room context | Remove |
| R5 | Watermark or overlay across the content | Remove |
| R6 | Duplicate (same bytes, or visually identical) | Keep one copy, the highest resolution |
| R7 | Wrong room folder | Relabel, **after review only** |
| K1 | Empty room | Keep as a negative example, max ~5% |
| K2 | 3D render | Keep, tagged |
| K3 | Black-and-white | Keep, tagged |

Privacy (R2) comes second, ahead of all the quality rules: it is a legal problem, not a model problem.
**Quarantine is not deletion.** A photo with its faces blurred may still be usable.

**Some rules only exist because this set was scraped from the web.** Customers photographing their own
homes don't upload floor plans, restaurants or watermarked stock photos, so R1, R3 and R5 are a one-off
cleanup of this dataset. Customer uploads only need R2, R4, R6, R7 and K1 (§7).

## 3. The process: automatic first, a person for the uncertain middle

| Step | What it does | Tool |
|---|---|---|
| 1 | Inventory: size, resolution, md5 hash, perceptual hash | Pillow, imagehash |
| 2 | Duplicates: same md5, or perceptual-hash distance ≤ 6 of 64 bits, grouped with union-find | imagehash |
| 3 | Scores every policy category by comparing the image to a short text description of it; also colour saturation and an image embedding | CLIP ViT-B/32 (zero-shot) |
| 4 | Person boxes, and how much of the image the largest one covers | YOLOv8s (COCO) |
| 5 | Applies the policy. Each rule has an **AUTO** threshold (act on it) and a **REVIEW** threshold (a person decides) | — |
| 6 | Groups photos of the same scene and splits train/val/test **by group** | CLIP embeddings |
| 7 | Contact sheets for each category and band, plus a random audit sample of kept images | Pillow |
| 8 | Estimates how many bad images were missed, from the human-audited sample | Wilson interval |

**Why a hybrid?** A fully manual pass over 5.8k images takes about a day and isn't repeatable. A fully
automatic pass is wrong often enough on the ambiguous categories that it would silently remove good
images (see R7 below). So the cheap, reliable signals act on their own, and only about 4% of images
(242) reach a person. Every threshold is a constant at the top of one file, so the whole run can be
reproduced.

**Thresholds were set by looking at what each one catches, not by guessing.** Two of my first guesses
were wrong, and the review sheets caught both:

- **Black-and-white (K3).** My first rule (mean saturation ≤ 0.06) flagged 184 images, and *every one*
  was a bright white bathroom or kitchen in colour. Genuine greyscale photos score exactly 0.0, so the
  threshold is now 0.01 and flags 13. A sepia print (0.07) is now missed, which I accept.
- **Wrong folder (R7).** At an automatic threshold of 0.90, about half the flags were open-plan spaces
  (sofa, kitchen and dining table in one shot). The policy says those keep their folder. R7 is now
  review-only and never automatic.

## 4. Results

| Category | Automatic | Sent to review | Precision of automatic flags* |
|---|---:|---:|---|
| R1 Not a photo | 59 | 19 | ~100% (6 of them are wall-art mock-ups, a borderline case, see below) |
| R2 People | 73 | 40 | ~92% (false positives are people in posters and canvases) |
| R3 Not a home | 49 | 67 | ~88% (misses: a plant-filled home, a Moroccan-style lounge) |
| R4 Close-up | 31 | 10 | ~90% |
| R5 Watermark | 1 | 9 | 9 of 9 review flags were bad, though not all for watermarks |
| R6 Duplicate copies | 25 | — | 25 of 25 (21 groups, including a 6-image wall-art mock-up family) |
| **Removed / quarantined / dropped** | **238** | **145** | |
| R7 Wrong folder | — | 97 | review only (see §3) |
| K1 Empty room (kept as negatives) | 58 | — | most are truly empty; some are sparsely furnished flats, so confirm before use (§4) |
| K2 Render (kept, tagged) | 441 | — | not checked closely: CLIP also calls many staged photos "renders" |
| K3 Black-and-white (kept, tagged) | 13 | — | correct after the fix |

\* Precision = how many automatic flags were right. I judged it by inspecting the contact sheets in
`output/sheets/` (regenerated by step 7; not in the public repo, see README): one reviewer (me, with a little help from Claude), no second opinion. Treat these figures as ±5 points.
**The 145 review-band images have not yet been reviewed.** Until they are, step 6 leaves them out of
every split.

After cleaning, **5,420 images** remain for training. They split 3,845 / 795 / 780 (train/val/test) across
**48 same-scene groups covering 139 images**, and each group sits entirely inside one split.

### How many did we miss?

The 150-image random sample of *kept* images (seeded, `output/audit_sample.csv`) contained 4 bad and 4
borderline images:

|  | Rate | 95% CI | Extrapolated to 5,323 kept |
|---|---|---|---|
| Strict (bad only) | 2.7% | 1.0–6.7% | **~140 missed** (55–355) |
| Loose (bad + borderline) | 5.3% | 2.7–10.2% | ~280 missed (145–540) |

The misses were two shutterstock watermarks, a hotel breakfast bar and a product shot of a dish rack. **The
watermark detector is the weakest link.** CLIP sees a room, not the faint text over it: the missed
shutterstock photo `Living Room/3245` scored just 0.08 for "watermark". The first fix would be OCR on the
bottom strip and the diagonal of each image, because stock watermarks are text. It is cheap and it
catches the most misses. It is only needed for this scraped set: customers don't upload stock photos.

### Borderline cases, and how I decided

1. **Wall-art mock-ups** (`Living Room/2751`, `4932`): a real-looking sofa under a framed print, made to
   sell the print. **Removed under R1.** The room is usually composited and the same scene repeats with
   different prints. Six near-identical copies were in the set.
2. **Hotel bedroom vs. banquet hall.** A hotel room with a bed and nightstands has the same objects as a
   home: **kept**. A banquet hall with 40 chairs would teach wrong counts: **removed (R3).**
3. **Open-plan rooms flagged as the wrong folder.** These **keep their folder.** The detector learns
   objects, not room labels, so a wrong room label costs little. Relabelling them aggressively would add
   noise.
4. **People in artwork** (`Bedroom/1209`, a Bruce Lee canvas over a bed). Not a privacy issue: **keep.**
   The person detector flags it anyway, which is why figures that cover little of the image go to review,
   not straight to removal.
5. **Sparsely furnished flat tagged "empty room"** (`Living Room/2537`, which has one sofa): the policy
   says it's an **ordinary positive image**, not a negative. This mistake is not harmless. Used as a
   negative (no boxes), it would teach the model that a sofa is background. So **K1 negatives must be
   confirmed by a person** before training. That is cheap: 58 images.
6. **Kitchen trolley product shot** (`Kitchen/7861`): it is movable furniture, but it's a catalogue shot
   with no room around it. **Removed (R4).** Customers don't photograph single items like that.

Two of these cases are mistakes the pipeline made against its own policy, in opposite directions:
- **A miss:** `Living Room/4932`, the copy kept from the mock-up family, should have been removed under
  R1. CLIP scored it as an ordinary living room, so it is still in the training set.
- **A false alarm:** `Bedroom/1209` should have been kept, because the person is a painting. YOLO saw a
  large person and quarantined it automatically. The quarantine queue therefore needs a quick human
  pass before anything is permanently excluded.

### What the rules can't catch

The policy is a closed list of problems I had already seen in a random sample. A new kind of bad image
(a phone screenshot, say) has no description, so CLIP pushes it into the nearest category, possibly a
room. The safety net is the random audit of *kept* images: it doesn't depend on the rules, so it
surfaces what they missed, and adding a new category is a one-line prompt change plus a re-run. I also
tested a catch-all ("the five room scores add up to less than 0.5 → review"). It flagged 475 kept images,
mostly staged photos CLIP calls renders, and caught only 1 of my 8 audit misses. The misses weren't new
kinds of image, but known kinds CLIP misjudged.

## 5. Object taxonomy

The rule for including a class: **it usually moves with the customer, it changes the volume or the crew
(roughly ≥ 0.1 m³, or comes in counts that add up), and it can be told apart in a photo.** Classes are
merged when they have similar volume and get confused in photos.

| Class | Covers | Why |
|---|---|---|
| `sofa` | 2–3 seat, sectional, sofa bed | Largest common item; sectionals counted as one |
| `armchair` | armchair, recliner, accent chair | ~0.5–0.8 m³, different from a dining chair |
| `bed` | frame + mattress, any size | Size is an attribute later, not a class |
| `wardrobe` | **freestanding** wardrobe | Fitted ones stay with the house (see below) |
| `chest_of_drawers` | dresser, chest | Common in bedrooms |
| `nightstand` | bedside table | Small but counted in pairs |
| `shelving` | bookcase, open shelving unit | Volume, plus boxes of contents |
| `cabinet` | sideboard, display cabinet, TV unit | Freestanding storage, merged |
| `dining_table` | any dining table | Size is an attribute later |
| `small_table` | coffee table, side table | Similar volume, often confused |
| `chair` | dining, office, stool | Each is small; counts add up |
| `desk` | desk, dressing table | |
| `tv` | TV, monitor > 40" | Fragile, packed specially |
| `refrigerator` | freestanding fridge or freezer | Heavy, 2-person lift |
| `washing_machine` | washer, dryer | Heavy, needs disconnecting |
| `piano` | upright or grand | Rare, but the costliest to get wrong |

**Excluded:**
- **Built-ins:** kitchen units, built-in ovens and hobs, baths, toilets, sinks, showers, fireplaces,
  radiators, fitted wardrobes. They stay with the house. That makes the whole Bathroom folder mostly
  negatives, which is correct.
- **Small items:** lamps, plants, cushions, decor, small appliances. They don't change a quote one by one;
  a per-room allowance of boxes covers them better than detection.
- **Curtains, light fittings, rugs:** small, or hard to judge in a photo.

**The hard one is fitted vs. freestanding wardrobes.** They look alike in a photo. I'd detect both as
`wardrobe` and ask the customer to confirm "built-in?" on the inventory screen, not train the model on it.

## 6. What I didn't run: the baseline, and proving cleaning helped

**Baseline (step 5).**
1. Auto-label about 500 cleaned training images with an open-vocabulary detector (Grounding DINO through
   Roboflow auto-label, prompted with the 16 class names).
2. Hand-correct the boxes. This step is the bottleneck, at about 1 minute per image.
3. Train a YOLOv8 or RF-DETR model in Roboflow on `split.csv`.
4. Report AP50 and recall **per class**: an averaged number would hide `piano`.

**Did cleaning help? (step 6)** How I'd prove it rather than assume it:

1. Build **one fixed, clean, group-split test set** and label it once. All models are scored on it.
   Scoring on a dirty test set would reward learning watermarks and duplicates.
2. Train three models with the same settings and 3 seeds each:
   - **A**, the raw data;
   - **B**, the cleaned data;
   - **C**, the raw data minus the *same number* of randomly chosen images.

   C separates "less data" from "better data". If B ≈ C, cleaning only removed volume.
3. Compare per-class AP, and **volume error per room** (estimated m³ vs. true m³), which is the number the
   business actually feels.
4. Also score model A on a **random split vs. a group split**. I expect the random split to look better,
   because duplicates and same-room shots leak into its test set.

I expect the clearest benefit of cleaning to be **evaluation we can trust**, not higher accuracy. Only
6.6% was removed, so the change in training quality may sit within seed noise. A leaking test set,
though, would make every later decision rest on an inflated number.

## 7. Questions from the brief

**Near-duplicates and the split.** Perceptual hashing catches copies: 25 dropped. A "same room from a
slightly different angle" pair doesn't share pixels, so step 6 groups by CLIP-embedding similarity
(≥ 0.90) and keeps each group within one split. I lowered the threshold from 0.93 after finding real
same-room pairs at 0.916 (`Bathroom/1877` and `8386`). Grouping too much only makes the split a little
less random. Grouping too little leaks the test set. The two largest groups (15 and 13 images) are
different flats by the same photographer, chained together because each photo resembles the next.
That is harmless, since the photographer's style would leak too, and each split's room mix stayed within
2 points. In production, a *property id* gives this grouping
for free: always split by property.

**Empty rooms: keep, as capped negatives.** Customers who are moving out photograph half-empty rooms. A
detector that has never seen "nothing here" will imagine a sofa, and that imagined sofa adds volume to the
quote, so the customer is over-charged and may walk away. Negatives are cheap (no boxes to draw). I cap
them at ~5% so they don't push the model towards missing things. 58 tagged (1.1%) is well under the cap.

**People and personal items.** 113 images are quarantined, plus 40 in review. Real customer uploads will
be worse: family photos on walls, children, letters showing addresses, screens. That calls for blurring
faces and text **when the photo arrives, before anything enters a training pool**, consent wording at
upload, and a retention limit. This is a legal and trust problem first and a model problem second.

**Running continuously.** Every upload goes through the checks that matter for real customer photos:
duplicates, people, close-ups, wrong room and empty rooms (§2). They are cheap: hashes in milliseconds,
CLIP and YOLO in about 50 ms on a GPU. Then:

- **Customer-facing:** a flag never silently rejects a photo. "This looks like a floor plan. Can you
  take a photo of the room?" turns a bad image into a good one while the customer is still in the house.
- **Training pool:** an image joins only after the automatic checks pass, with faces and text blurred.
  Review-band images queue for a person.
- **Monitoring:** weekly flag rates per category. A jump means drift or a new kind of bad image. The
  150-image audit is repeated monthly, so the miss estimate stays current.
- **Policy versioning:** each decision records which policy version made it. When a rule changes, the
  affected images are re-scored, not re-collected.

**Wrongly deleting a good image vs. keeping a bad one.**
- **For training,** deleting one good image costs almost nothing among thousands, *unless it holds a rare
  class* (a piano), where every example counts. Keeping a bad image is usually mild noise. Two cases are
  not mild: **duplicates that leak into the test set**, which corrupt every decision based on the
  metrics, and **privacy**, a legal cost with no ceiling.
- **For a live quote,** wrongly rejecting a customer photo loses items and leads to under-quoting.

So nothing is hard-deleted. Removal means quarantine (it can be reversed), automatic action happens only
where precision was about 90% or better, and privacy has the lowest threshold of any rule.

## 8. Limitations

- **Domain gap.** Professional, wide-angle, staged photos are not phone photos taken in cluttered rooms.
  A model trained only on these will likely do worse on real customer photos than its metrics suggest.
  The most valuable next dataset is 200 real customer photos, even unlabelled, to measure that gap.
- **Precision figures come from one reviewer** reading contact sheets. The audit should be repeated with
  a second person, measuring how often the two agree.
- **CLIP labels "render" loosely.** The 441 render tags include many staged real photos. The tag is only
  used for a later comparison, so it does no harm, but the count should not be trusted.
