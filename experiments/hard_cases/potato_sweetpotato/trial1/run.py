"""Potato / sweet potato trial 1 (PREREG.md): retrain TV-14's second head with 32 new photos, score once.

    python experiments/hard_cases/potato_sweetpotato/trial1/run.py

Writes result.json; work files in work/ (not committed).
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
WORK = HERE / "work"
COL = Path("D:/AI/potato_sweetpotato_collection")
BASE_DATA = REPO / "experiments/vegetable_expansion/greenonion_condition/trial3/work/all.npz"   # TV-14's head data
TRAINER = REPO / "experiments/vegetable_expansion/greenonion_condition/trial3/train15w.py"
TV14_SHA = "4ec7567bb319c5458401a4cf5a63cf19ac6696e6697cb98afc5992dfac56b0b7"
sys.path.insert(0, str(REPO / "src"))
from decision import decide, held_back  # noqa: E402
from labels import CLASS_NAMES  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load():
    rows = list(csv.DictReader(open(HERE / "photos.csv", encoding="utf-8")))
    feats = {}
    for name in ("potato_features.npz", "sp_features.npz"):
        f = np.load(COL / name)
        for i, path in enumerate(f["ids"]):
            feats[str(path)] = (f["X"][i], f["b"][i], str(f["sha256"][i]))
    for r in rows:
        if feats[r["file"]][2] != r["sha256"] or sha(COL / r["file"]) != r["sha256"]:
            raise SystemExit(f"sha256 differs: {r['file']}")
    X = np.array([feats[r["file"]][0] for r in rows], np.float32)
    b = np.array([feats[r["file"]][1] for r in rows], np.float32)
    return rows, X, b


def answers(ck, b, X):
    a = decide(torch.tensor(b), ck, torch.tensor(X))
    hb = held_back(a)
    return ["unknown" if u else CLASS_NAMES[int(i)] for u, i in zip(a.unknown, a.index)], hb.tolist()


def main():
    if sha(REPO / "model.pth") != TV14_SHA:
        raise SystemExit("model.pth is not TV-14")
    WORK.mkdir(exist_ok=True)
    rows, X, b = load()
    train = np.array([r["split"] == "train" for r in rows])
    y = np.array([CLASS_NAMES.index(r["label"]) for r in rows])
    d = dict(np.load(BASE_DATA))
    d["train_X"] = np.concatenate([d["train_X"], X[train]]).astype(np.float32)
    d["train_y"] = np.concatenate([d["train_y"], y[train]]).astype(np.int16)
    d["train_tag"] = np.concatenate([d["train_tag"], np.full(int(train.sum()), "potato_sweetpotato_t1", dtype=d["train_tag"].dtype)])
    np.savez(WORK / "data.npz", **d)
    r = subprocess.run([sys.executable, str(TRAINER), "--model", str(REPO / "model.pth"), "--data", str(WORK / "data.npz"),
                        "--out", str(WORK / "candidate.pth"), "--tau", "0.8"], capture_output=True, text=True, cwd=REPO / "src")
    if r.returncode:
        raise SystemExit(r.stderr)
    tv14 = torch.load(REPO / "model.pth", map_location="cpu", weights_only=True)
    cand = torch.load(WORK / "candidate.pth", map_location="cpu", weights_only=True)
    test = ~train
    out = {"train_log": r.stdout.strip().splitlines()[-1], "n_train": int(train.sum()), "n_test": int(test.sum())}
    per_photo = []
    for name, ck in (("TV-14", tv14), ("C", cand)):
        ans, hb = answers(ck, b[test], X[test])
        labels = [rw["label"] for rw, t in zip(rows, test) if t]
        res = {}
        for lab in ("potato_fresh", "sweetpotato_fresh"):
            m = [i for i, l in enumerate(labels) if l == lab]
            res[lab] = {"n": len(m), "right": sum(ans[i] == lab for i in m), "shown_right": sum(ans[i] == lab and not hb[i] for i in m),
                        "answers": [ans[i] for i in m]}
        res["right"] = sum(v["right"] for k, v in res.items() if isinstance(v, dict))
        out[name] = res
        per_photo.append(ans)
    out["per_photo"] = [{"file": rw["file"], "label": rw["label"], "TV-14": a, "C": c}
                        for rw, a, c in zip([rw for rw, t in zip(rows, test) if t], *per_photo)]
    # development 969 (right_with_condition counts green onion condition too)
    dev = WORK / "compare_on_dev.json"
    r = subprocess.run([sys.executable, str(REPO / "tools/compare_on_dev.py"), str(dev), f"C={WORK / 'candidate.pth'}"],
                       capture_output=True, text=True, cwd=REPO)
    if r.returncode:
        raise SystemExit(r.stderr)
    sysd = json.loads(dev.read_text(encoding="utf-8"))["systems"]
    g = lambda s: sysd[s]["_all_labelled"]  # noqa: E731
    keys = ("potato_fresh", "potato_rotten", "sweetpotato_fresh", "sweetpotato_rotten")
    out["dev"] = {s: {"right_with_condition": g(s)["right_with_condition"], **{k: g(s)["classes"][k]["right_with_condition"] for k in keys}}
                  for s in ("TV-14", "C")}
    t, c = out["TV-14"], out["C"]
    out["P1"] = {"TV-14": t["right"], "C": c["right"], "pass": c["right"] > t["right"]}
    out["P2"] = {"pass": all(c[k]["right"] >= t[k]["right"] for k in ("potato_fresh", "sweetpotato_fresh"))}
    floor = {"right_with_condition": 870, "potato_fresh": 107, "potato_rotten": 126, "sweetpotato_fresh": 51, "sweetpotato_rotten": 17}
    out["P3"] = {"floor": floor, "pass": all(out["dev"]["C"][k] >= v for k, v in floor.items())}
    out["candidate_qualifies"] = out["P1"]["pass"] and out["P2"]["pass"] and out["P3"]["pass"]
    (HERE / "result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_photo"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
