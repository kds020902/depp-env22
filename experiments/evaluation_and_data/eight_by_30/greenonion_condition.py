"""Green onion condition on 30 photos the trial 3 candidate never trained on: 15 development fresh photos (own draw,
seed 0; not the same draw as run.py) + 15 of the 18 spoiled final-test photos (seed 0; the final test was already scored once, so this is a re-use).
TV-13 does not judge green onion condition (its answers are counted for comparison only).

    python experiments/evaluation_and_data/eight_by_30/greenonion_condition.py
"""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools")); sys.path.insert(0, str(REPO / "src"))
from compare_on_dev import development_sets  # noqa: E402
from decision import decide, held_back  # noqa: E402
from labels import CLASS_NAMES  # noqa: E402

bs, Xs, ys = [], [], []
for name, (b, X, y) in development_sets().items():
    if y is not None:
        bs.append(b); Xs.append(X); ys += y
b, X, y = torch.cat(bs), torch.cat(Xs), np.array(ys)
fr = np.where(y == "greenonion_fresh")[0]
FT = REPO / "experiments/vegetable_expansion/greenonion_condition/final_test"
f = np.load(FT / "features.npz"); rows = list(csv.DictReader(open(FT / "test_photos.csv", encoding="utf-8")))
sp = np.array([i for i, r in enumerate(rows) if r["condition"] == "spoiled"])
fsel = np.random.default_rng(0).choice(fr, 15, replace=False)
ssel = np.random.default_rng(0).choice(sp, 15, replace=False)
B = torch.cat([b[fsel], torch.tensor(f["b"][ssel])]); XX = torch.cat([X[fsel], torch.tensor(f["X"][ssel])])
truth = np.array(["greenonion_fresh"] * 15 + ["greenonion_rotten"] * 15)
out = {}
for name, p in (("TV-13", REPO / "model.pth"), ("trial3 candidate", REPO / "experiments/vegetable_expansion/greenonion_condition/trial3/work/candidate.pth")):
    a = decide(B, torch.load(p, map_location="cpu", weights_only=True), XX)
    unk, hb = a.unknown.numpy(), held_back(a).numpy()
    ans = np.array(["unknown" if u else CLASS_NAMES[int(i)] for u, i in zip(unk, a.index)])
    kind = np.array([x.startswith("greenonion_") for x in ans])
    r = {}
    for c in ("greenonion_fresh", "greenonion_rotten"):
        m = truth == c
        right = ans == truth
        r[c] = {"n": 15, "kind_right": int(kind[m].sum()), "kind_and_condition_right": int(right[m].sum()),
                "turned_away": int(unk[m].sum()), "held_back": int(hb[m].sum()), "shown_right": int((right & ~hb & ~unk)[m].sum())}
    out[name] = r
(Path(__file__).parent / "greenonion_condition.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
