"""Potato / sweet potato trial 1: the photo list and its train/test split (PREREG.md). Run once, before any training.

    python experiments/potato_sweetpotato/trial1/make_split.py

Photos were collected on 2026-12-03 (Antigravity: potato.csv, Codex: sweetpotato.csv) and reviewed by eye by Claude
(claude_review_*.csv in D:/AI/potato_sweetpotato_collection). Purple potatoes and the single spoiled sweet potato are
left out of training and testing (user's choice of Claude's recommendation). Features were made with
experiments/sweetpotato_more/features_from_folder.py (potato_features.npz, sp_features.npz).
Split by source group (the photographer): sha1("pspt1:" + group) mod 10 < 6 -> train, else test.
Writes photos.csv (file, label, group, split, sha256).
"""

import csv
import hashlib
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COL = Path("D:/AI/potato_sweetpotato_collection")
PURPLE = set("057 064 072 074 076 081 083 084 085".split())
DUP_POTATO = {"004", "005", "018"}          # near-duplicates of existing data (claude_review_potato.csv)
DUP_SP = {"005", "025", "026"}              # near-duplicates of existing data (claude_review_sweetpotato.csv)


def rows():
    out = []
    pot = list(csv.DictReader(open(COL / "potato.csv", encoding="utf-8-sig")))
    feats = np.load(COL / "potato_features.npz")
    for path, sha in zip(feats["ids"], feats["sha256"]):
        k = Path(str(path)).stem
        if k in PURPLE or k in DUP_POTATO:
            continue
        note = pot[int(k) - 1]["note"]
        m = re.search(r"\[by ([^\]]+)\]", note)
        out.append({"file": str(path), "label": "potato_fresh", "group": "p:" + (m.group(1) if m else k), "sha256": str(sha)})
    sp = list(csv.DictReader(open(COL / "sweetpotato.csv", encoding="utf-8-sig")))
    feats = np.load(COL / "sp_features.npz")
    for path, sha in zip(feats["ids"], feats["sha256"]):
        if "codex_rotten" in str(path):
            continue                                   # one spoiled photo only: reported, not used
        k = Path(str(path)).stem
        if k in DUP_SP:
            continue
        m = re.search(r"source_group=([^;]+)", sp[int(k) - 1]["note"])
        out.append({"file": str(path), "label": "sweetpotato_fresh", "group": "s:" + (m.group(1).strip() if m else k), "sha256": str(sha)})
    for r in out:
        r["split"] = "train" if int(hashlib.sha1(("pspt1:" + r["group"]).encode()).hexdigest()[:8], 16) % 10 < 6 else "test"
    return out


def main():
    out = rows()
    with open(HERE / "photos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "group", "split", "sha256"])
        w.writeheader()
        w.writerows(out)
    for lab in ("potato_fresh", "sweetpotato_fresh"):
        for sp in ("train", "test"):
            sel = [r for r in out if r["label"] == lab and r["split"] == sp]
            print(lab, sp, len(sel), "photos", len({r["group"] for r in sel}), "groups")


if __name__ == "__main__":
    main()
