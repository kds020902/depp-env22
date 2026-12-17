"""Audit record for the final test (not a second scoring): recompute the same frozen answers from features.npz with the
same two models and write per_photo.csv; stop if the totals differ from result.json. No decision is made from this file.

    python experiments/vegetable_expansion/greenonion_condition/final_test/per_photo.py
"""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check import CANDIDATE, REPO, problems  # noqa: E402
from score import counts  # noqa: E402
sys.path.insert(0, str(REPO / "src"))
from decision import decide, held_back  # noqa: E402
from labels import CLASS_NAMES  # noqa: E402

bad = problems()
if bad:
    sys.exit("integrity FAILED:\n  " + "\n  ".join(bad))
rows = list(csv.DictReader(open(HERE / "test_photos.csv", encoding="utf-8")))
f = np.load(HERE / "features.npz"); X, b = f["X"].astype(np.float32), f["b"].astype(np.float32)
cond = np.array([r["condition"] for r in rows])
res = json.loads((HERE / "result.json").read_text(encoding="utf-8"))
out = [{"path": r["path"].split("/")[-1], "condition": r["condition"], "group": r["group"]} for r in rows]
for name, p in (("TV-13", REPO / "model.pth"), ("C", CANDIDATE)):
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if counts(ck, b, X, cond) != res[name]:
        sys.exit(f"{name}: recomputed totals differ from result.json")
    a = decide(torch.tensor(b), ck, torch.tensor(X)); hb = held_back(a)
    for i, o in enumerate(out):
        o[f"{name}_answer"] = "unknown" if a.unknown[i] else CLASS_NAMES[int(a.index[i])]
        o[f"{name}_prob"] = round(float(a.probability[i]), 3)
        o[f"{name}_held_back"] = bool(hb[i])
with open(HERE / "per_photo.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("totals match result.json; wrote per_photo.csv")
