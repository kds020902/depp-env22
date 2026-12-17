"""Potato / sweet potato trial 2 (PREREG.md): a potato-vs-sweet-potato re-check after TV-14's answer.

    python experiments/hard_cases/potato_sweetpotato/trial2/run.py
Writes result.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
COL = Path("D:/AI/potato_sweetpotato_collection")
TV14_SHA = "4ec7567bb319c5458401a4cf5a63cf19ac6696e6697cb98afc5992dfac56b0b7"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
from compare_on_dev import development_sets, tally  # noqa: E402
from decision import decide, held_back  # noqa: E402
from labels import CLASS_NAMES  # noqa: E402

POT, SP = (2, 3), (12, 13)
PURPLE = set("057 064 072 074 076 081 083 084 085".split())


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def train_checker():
    d = np.load(REPO / "experiments/vegetable_expansion/greenonion_condition/trial3/work/all.npz")
    y = d["train_y"].astype(int)
    m = np.isin(y, POT + SP)
    X = [d["train_X"][m]]
    t = [np.isin(y[m], SP).astype(int)]
    more = np.load(REPO / "experiments/hard_cases/sweetpotato_more/features.npz")
    X.append(more["X"]); t.append(np.ones(len(more["X"]), int))
    X, t = unit(np.concatenate(X)), np.concatenate(t)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(X, t)
    return clf, {"potato_rows": int((t == 0).sum()), "sweetpotato_rows": int((t == 1).sum())}


def tv14_answers(ck, b, X):
    a = decide(torch.as_tensor(b), ck, torch.as_tensor(X))
    return a.index.numpy().copy(), a.unknown.numpy(), held_back(a).numpy()


def recheck(index, unknown, X, clf, t):
    p = clf.predict_proba(unit(X))[:, 1]
    out = index.copy()
    for i in range(len(out)):
        if unknown[i]:
            continue
        if out[i] in POT and p[i] >= t:
            out[i] = SP[POT.index(out[i])]
        elif out[i] in SP and p[i] <= 1 - t:
            out[i] = POT[SP.index(out[i])]
    return out


def names(index, unknown):
    return ["turned_away" if u else CLASS_NAMES[int(i)] for i, u in zip(index, unknown)]


def main():
    if hashlib.sha256((REPO / "model.pth").read_bytes()).hexdigest() != TV14_SHA:
        raise SystemExit("model.pth is not TV-14")
    ck = torch.load(REPO / "model.pth", map_location="cpu", weights_only=True)
    clf, sizes = train_checker()
    out = {"checker": sizes}

    # development sets: choose t (species right on potato / sweet potato photos), then the S3 regression check
    dev = {name: (b.numpy(), X.numpy(), y) for name, (b, X, y) in development_sets().items() if y is not None}
    base = {n: tv14_answers(ck, b, X) for n, (b, X, y) in dev.items()}

    def species_right(t):
        right = 0
        for n, (b, X, y) in dev.items():
            idx, unk, _ = base[n]
            ans = recheck(idx, unk, X, clf, t) if t is not None else idx
            for lab, a, u in zip(y, ans, unk):
                if lab.split("_")[0] in ("potato", "sweetpotato") and not u:
                    right += CLASS_NAMES[int(a)].split("_")[0] == lab.split("_")[0]
        return right
    grid = {str(t): species_right(t) for t in (0.6, 0.7, 0.8, 0.9, 0.95)}
    t = max((0.6, 0.7, 0.8, 0.9, 0.95), key=lambda v: (grid[str(v)], v))
    out["t_grid_dev_species_right"] = {"TV-14": species_right(None), **grid}
    out["t"] = t

    labels, ans14, ansc, held = [], [], [], []
    for n, (b, X, y) in dev.items():
        idx, unk, hb = base[n]
        labels += list(y); ans14 += names(idx, unk); ansc += names(recheck(idx, unk, X, clf, t), unk); held += list(hb)
    keys = ("potato_fresh", "potato_rotten", "sweetpotato_fresh", "sweetpotato_rotten")

    def dev_counts(ans):
        tl = tally(labels, ans, held)
        return {"right_with_condition": tl["right_with_condition"],
                **{k: sum(a == k for a, l in zip(ans, labels) if l == k) for k in keys}}
    out["dev"] = {"TV-14": dev_counts(ans14), "C": dev_counts(ansc)}

    # the new photos (never used by the checker)
    rows = list(csv.DictReader(open(REPO / "experiments/hard_cases/potato_sweetpotato/trial1/photos.csv", encoding="utf-8")))
    feats = {}
    for name in ("potato_features.npz", "sp_features.npz"):
        f = np.load(COL / name)
        for i, path in enumerate(f["ids"]):
            feats[str(path)] = (f["X"][i], f["b"][i], str(f["sha256"][i]))
    for r in rows:
        if feats[r["file"]][2] != r["sha256"]:
            raise SystemExit(f"sha256 differs: {r['file']}")
    X = np.array([feats[r["file"]][0] for r in rows]); b = np.array([feats[r["file"]][1] for r in rows])
    idx, unk, _ = tv14_answers(ck, b, X)
    a14, ac = names(idx, unk), names(recheck(idx, unk, X, clf, t), unk)
    res = {}
    for name, ans in (("TV-14", a14), ("C", ac)):
        res[name] = {lab: sum(a == r["label"] for a, r in zip(ans, rows) if r["label"] == lab) for lab in ("potato_fresh", "sweetpotato_fresh")}
        res[name]["right"] = sum(res[name].values())
    out["new48"] = res
    out["new48_per_photo"] = [{"file": r["file"], "label": r["label"], "TV-14": a, "C": c} for r, a, c in zip(rows, a14, ac)]
    # purple potatoes, reference only
    f = np.load(COL / "potato_features.npz")
    pm = [i for i, p in enumerate(f["ids"]) if Path(str(p)).stem in PURPLE]
    pidx, punk, _ = tv14_answers(ck, f["b"][pm], f["X"][pm])
    out["purple_reference"] = {"TV-14": names(pidx, punk), "C": names(recheck(pidx, punk, f["X"][pm], clf, t), punk)}

    t14, c = res["TV-14"], res["C"]
    out["S1"] = {"TV-14": t14["right"], "C": c["right"], "pass": c["right"] > t14["right"]}
    out["S2"] = {"pass": all(c[k] >= t14[k] for k in ("potato_fresh", "sweetpotato_fresh"))}
    floor = {"right_with_condition": 870, "potato_fresh": 107, "potato_rotten": 126, "sweetpotato_fresh": 51, "sweetpotato_rotten": 17}
    out["S3"] = {"floor": floor, "pass": all(out["dev"]["C"][k] >= v for k, v in floor.items())}
    out["candidate_qualifies"] = out["S1"]["pass"] and out["S2"]["pass"] and out["S3"]["pass"]
    (HERE / "result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "new48_per_photo"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
