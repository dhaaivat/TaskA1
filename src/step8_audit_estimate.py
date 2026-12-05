"""Step 8 - How many bad images did we miss?

A person fills `human_verdict` in output/audit_sample.csv for the random sample of KEPT images
(step 7): ok / bad / borderline, plus the policy rule it breaks. The bad rate in the sample,
with a 95% Wilson interval, extrapolated to all kept images = estimated misses.

Two numbers are reported: strict (only 'bad') and loose ('bad' + 'borderline').
"""
from collections import Counter
from math import sqrt

from common import read_csv


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


audit = read_csv("audit_sample.csv")
assert all(r["human_verdict"] for r in audit), "fill human_verdict for every row first"
kept = sum(r["action"].startswith("keep") for r in read_csv("decisions.csv"))
n = len(audit)
verdicts = Counter(r["human_verdict"] for r in audit)
print(f"audited {n} of {kept} kept images: {dict(verdicts)}")

for label, k in [("strict (bad)", verdicts["bad"]), ("loose (bad + borderline)", verdicts["bad"] + verdicts["borderline"])]:
    lo, hi = wilson(k, n)
    print(f"{label:26s} {k}/{n} = {k / n:.1%}  95% CI {lo:.1%}-{hi:.1%}"
          f"  ->  ~{round(k / n * kept)} missed (range {round(lo * kept)}-{round(hi * kept)})")

print("\nmisses by policy rule:", dict(Counter(r["rule"] for r in audit if r["human_verdict"] != "ok")))
