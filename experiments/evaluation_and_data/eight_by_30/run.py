"""TV-13 on 30 development photos per vegetable (8 x 30), drawn once with seed 0 from the labelled development sets that
tools/compare_on_dev.py uses (15 fresh + 15 rotten when there are enough: onions 25 + 5; green onions 15 dev fresh + 15 of the user's spoiled photos, kind only). No blind test is read.

    python experiments/evaluation_and_data/eight_by_30/run.py
"""
import json, sys
from collections import Counter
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
# green onions: the development sets hold 20 fresh and no spoiled ones; add the user's spoiled green onion photos
# (experiments/vegetable_expansion/greenonion_condition/trial3, never used to train TV-13), answered by kind only
import csv
g = np.load(REPO / "experiments/vegetable_expansion/greenonion_condition/trial3/features.npz")
rows = list(csv.DictReader(open(REPO / "experiments/vegetable_expansion/greenonion_condition/trial3/photos.csv", encoding="utf-8")))
idx = {str(i): n for n, i in enumerate(g["ids"])}
sp = [idx[r["path"]] for r in rows if r["condition"] == "spoiled" and r["origin"].startswith("user")]
bs.append(torch.tensor(g["b"][sp])); Xs.append(torch.tensor(g["X"][sp])); ys += ["greenonion_rotten"] * len(sp)
b, X, y = torch.cat(bs), torch.cat(Xs), np.array(ys)
rng = np.random.default_rng(0)
species = sorted({c.rsplit("_", 1)[0] for c in y}, key=lambda s: CLASS_NAMES.index(s + "_fresh"))
pick, avail = [], {}
for s in species:
    fr, ro = np.where(y == s + "_fresh")[0], np.where(y == s + "_rotten")[0]
    avail[s] = (len(fr), len(ro))
    nr = min(15, len(ro)); nf = min(30 - nr, len(fr)); nr = 30 - nf
    pick += list(rng.choice(fr, nf, replace=False)) + list(rng.choice(ro, nr, replace=False))
pick = np.array(pick)
ck = torch.load(REPO / "model.pth", map_location="cpu", weights_only=True)
a = decide(b[pick], ck, X[pick]); hb = held_back(a).numpy(); unk = a.unknown.numpy()
ans = np.array(["unknown" if u else CLASS_NAMES[int(i)] for u, i in zip(unk, a.index)])
truth = y[pick]
out = {}
for s in species:
    m = np.array([t.startswith(s + "_") for t in truth])
    kind = np.array([x.startswith(s + "_") for x in ans]) & m
    full = (ans == truth) | (kind & (s == "greenonion"))
    out[s] = {"n": int(m.sum()), "fresh/rotten": [int((truth[m] == s + "_fresh").sum()), int((truth[m] == s + "_rotten").sum())],
              "available": avail[s], "kind_right": int(kind.sum()), "kind_and_condition_right": int(full[m].sum()),
              "turned_away": int(unk[m].sum()), "held_back": int(hb[m].sum()),
              "shown_right": int((full & ~hb & ~unk)[m].sum()), "shown": int((~hb & ~unk)[m].sum())}
tot = {k: sum(v[k] for v in out.values()) for k in ("n", "kind_right", "kind_and_condition_right", "turned_away", "held_back", "shown_right", "shown")}
res = {"per_species": out, "total": tot}
(Path(__file__).parent / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
for s, v in out.items():
    print(f"{s:12s} n{v['n']} f/r{v['fresh/rotten']} kind {v['kind_right']}/30 kind+cond {v['kind_and_condition_right']}/30 away {v['turned_away']} held {v['held_back']} shown {v['shown_right']}/{v['shown']}")
print(tot)
