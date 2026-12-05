# A1 — Dataset triage

The report is [REPORT.md](REPORT.md) and the rules are in [POLICY.md](POLICY.md). The code here is the evidence.

## Run

The extracted dataset must sit one folder up, as `../Images/<Room>/<file>.jpg`.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd src
python step1_inventory.py        # size, resolution, md5, perceptual hash   -> output/inventory.csv
python step2_duplicates.py       # exact + near-identical copies             -> output/duplicates.csv
python step3_clip_scores.py      # CLIP zero-shot category scores, embeddings -> output/clip_scores.csv
python step4_people.py           # YOLO person detection (privacy)           -> output/people.csv
python step5_apply_policy.py     # POLICY.md as code: one decision per image -> output/decisions.csv
python step6_groups_and_split.py # same-scene groups, train/val/test by group -> output/split.csv
python step7_review_sheets.py    # contact sheets for human review + audit   -> output/sheets/
# a person fills human_verdict in output/audit_sample.csv (ok / bad / borderline)
python step8_audit_estimate.py   # estimate of bad images we missed, with 95% CI
```

Each step reads the previous step's CSV and writes its own, so any step can be re-run alone.
Thresholds are constants at the top of each file.

**Not in this repo:** the dataset itself, and the contact sheets in `output/sheets/`. The sheets are
thumbnails of the provided photos, including identifiable people (policy rule R2), so they are
regenerated locally by step 7 rather than published. The CSVs in `output/` hold every decision and score.
