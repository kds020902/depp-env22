"""TV-14 (model.pth at commit 63a7bf9) on 8 x 30 photos, green onion condition included.

    python experiments/evaluation_and_data/eight_by_30/run_tv14.py

Seven vegetables: the same 210 development photos as run.py (same seed, same draw order). Green onions: TV-14 was trained
on the user's 130 green onion photos, so run.py's 15 user spoiled photos cannot be used; instead 15 development fresh
photos + 15 final-test spoiled photos (the same 30 as greenonion_condition.py; the final test was already scored once,
so this is a re-use). Development data: optimistic, not a blind test.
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
# run.py appended the user's spoiled green onions here; keep them in the pool so the draw for the other species is identical
g = np.load(REPO / "experiments/vegetable_expansion/greenonion_condition/trial3/features.npz")
rows = list(csv.DictReader(open(REPO / "experiments/vegetable_expansion/greenonion_condition/trial3/photos.csv", encoding="utf-8")))
idx = {str(i): n for n, i in enumerate(g["ids"])}
sp = [idx[r["path"]] for r in rows if r["condition"] == "spoiled" and r["origin"].startswith("user")]
bs.append(torch.tensor(g["b"][sp])); Xs.append(torch.tensor(g["X"][sp])); ys += ["greenonion_rotten"] * len(sp)
b, X, y = torch.cat(bs), torch.cat(Xs), np.array(ys)
rng = np.random.default_rng(0)
species = sorted({c.rsplit("_", 1)[0] for c in y}, key=lambda s: CLASS_NAMES.index(s + "_fresh"))
pick = []
for s in species:
    fr, ro = np.where(y == s + "_fresh")[0], np.where(y == s + "_rotten")[0]
    nr = min(15, len(ro)); nf = min(30 - nr, len(fr)); nr = 30 - nf
    sel = list(rng.choice(fr, nf, replace=False)) + list(rng.choice(ro, nr, replace=False))
    if s != "greenonion":
        pick += sel
B, XX, truth = b[pick], X[pick], list(y[pick])
# green onions: same 30 as greenonion_condition.py
fsel = np.random.default_rng(0).choice(np.where(y == "greenonion_fresh")[0], 15, replace=False)
FT = REPO / "experiments/vegetable_expansion/greenonion_condition/final_test"
f = np.load(FT / "features.npz"); trow = list(csv.DictReader(open(FT / "test_photos.csv", encoding="utf-8")))
ssel = np.random.default_rng(0).choice(np.array([i for i, r in enumerate(trow) if r["condition"] == "spoiled"]), 15, replace=False)
B = torch.cat([B, b[fsel], torch.tensor(f["b"][ssel])]); XX = torch.cat([XX, X[fsel], torch.tensor(f["X"][ssel])])
truth = np.array(truth + ["greenonion_fresh"] * 15 + ["greenonion_rotten"] * 15)

ck = torch.load(REPO / "model.pth", map_location="cpu", weights_only=True)
assert ck["version"] == "TV-14", ck["version"]
a = decide(B, ck, XX); hb = held_back(a).numpy(); unk = a.unknown.numpy()
ans = np.array(["unknown" if u else CLASS_NAMES[int(i)] for u, i in zip(unk, a.index)])
out = {}
for s in species:
    m = np.array([t.startswith(s + "_") for t in truth])
    kind = np.array([x.startswith(s + "_") for x in ans]) & m
    full = ans == truth
    out[s] = {"n": int(m.sum()), "fresh/rotten": [int((truth[m] == s + "_fresh").sum()), int((truth[m] == s + "_rotten").sum())],
              "kind_right": int(kind.sum()), "kind_and_condition_right": int(full[m].sum()),
              "turned_away": int(unk[m].sum()), "held_back": int(hb[m].sum()),
              "shown_right": int((full & ~hb & ~unk)[m].sum()), "shown": int((~hb & ~unk)[m].sum())}
tot = {k: sum(v[k] for v in out.values()) for k in ("n", "kind_right", "kind_and_condition_right", "turned_away", "held_back", "shown_right", "shown")}
(Path(__file__).parent / "result_tv14.json").write_text(json.dumps({"per_species": out, "total": tot}, indent=1, ensure_ascii=False), encoding="utf-8")
for s, v in out.items():
    print(f"{s:12s} f/r{v['fresh/rotten']} kind {v['kind_right']}/30 kind+cond {v['kind_and_condition_right']}/30 away {v['turned_away']} held {v['held_back']} shown {v['shown_right']}/{v['shown']}")
print(tot)
