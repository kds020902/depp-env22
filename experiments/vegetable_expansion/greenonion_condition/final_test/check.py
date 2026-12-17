"""Integrity checks for the final test only (final_test/PREREG.md). verify_trial_inputs.py refuses test photos
by design, so it is not used here. Any problem stops scoring (exit 1).

    python experiments/vegetable_expansion/greenonion_condition/final_test/check.py

(a) the user's dataset still matches user_lists.csv, and test_photos.csv matches the files (exists, sha256), no duplicate path;
(b) model.pth and the trial 3 candidate have the sha256 fixed in PREREG.md;
(c) no test photo shares a sha256 or a source with the 130 training/development photos (trial3/photos.csv);
(d) features.npz was made from exactly test_photos.csv, these photo bytes, this model.pth and this extractor;
(e) every excluded photo has a reason (excluded.csv).
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GC = HERE.parent
REPO = GC.parents[2]
ROOT = Path("D:/AI")
DATASET = ROOT / "green_onion_dataset/green_onion_dataset/final_dataset"
EXTRACTOR = REPO / "experiments/shared_tools/features_from_folder.py"
TV13_SHA = "d4bbed837df3be40722bfb725aea52bfd6b43fbcf8710e60378c7c3041beda4b"
CANDIDATE = GC / "trial3/work/candidate.pth"
CANDIDATE_SHA = "1ec9cb6ce3a2db1fd05f7df3e5b05f78be5928aa420798dfa63731e2fdd53571"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def problems(photos: Path = HERE / "test_photos.csv", features: Path = HERE / "features.npz", excluded: Path = HERE / "excluded.csv",
             model: Path = REPO / "model.pth", candidate: Path = CANDIDATE) -> list[str]:
    out = []
    r = subprocess.run([sys.executable, str(GC / "build_user_lists.py"), "--check", str(DATASET)], capture_output=True, text=True)
    if r.returncode:
        out.append("user dataset differs from user_lists.csv: " + (r.stdout + r.stderr).strip())
    if not photos.is_file():
        return out + [f"missing {photos.name}"]
    rows = list(csv.DictReader(open(photos, encoding="utf-8")))
    if not rows:
        out.append("test list is empty")
    paths = [x["path"] for x in rows]
    if len(set(paths)) != len(paths):
        out.append("duplicate paths in test list")
    for x in rows:
        p = ROOT / x["path"]
        if not p.is_file():
            out.append(f"missing photo {x['path']}")
        elif sha(p) != x["sha256"]:
            out.append(f"sha256 differs {x['path']}")
        if "test_holdout_open_once" not in x["path"]:
            out.append(f"not a test photo {x['path']}")
    # (b) models
    for name, p, want in (("model.pth", model, TV13_SHA), ("candidate", candidate, CANDIDATE_SHA)):
        if not p.is_file() or sha(p) != want:
            out.append(f"{name} sha256 is not the one fixed in PREREG.md")
    # (c) no overlap with the 130 training/development photos
    dev = list(csv.DictReader(open(GC / "trial3/photos.csv", encoding="utf-8")))
    dev_sha, dev_src = {x["sha256"] for x in dev}, {x["group"] for x in dev}
    for x in rows:
        if x["sha256"] in dev_sha:
            out.append(f"same photo in training/development: {x['path']}")
        if x["group"] in dev_src:
            out.append(f"source {x['group']} also in training/development: {x['path']}")
    # (d) feature cache provenance
    if not features.is_file():
        out.append(f"missing {features.name}")
    else:
        f = np.load(features)
        need = {"ids", "X", "b", "sha256", "model_sha256", "list_sha256", "extractor_sha256"}
        if need - set(f.files):
            out.append(f"features.npz lacks {sorted(need - set(f.files))}")
        else:
            if [str(i) for i in f["ids"]] != paths:
                out.append("features.npz ids differ from test_photos.csv")
            elif [str(s) for s in f["sha256"]] != [x["sha256"] for x in rows]:
                out.append("features.npz photo sha256 differ from test_photos.csv")
            if str(f["model_sha256"]) != TV13_SHA:
                out.append("features.npz not made with this model.pth")
            if str(f["list_sha256"]) != sha(photos):
                out.append("features.npz not made from this test_photos.csv")
            if str(f["extractor_sha256"]) != sha(EXTRACTOR):
                out.append("features.npz not made with this extractor")
    # (e) reasons for exclusions
    if not excluded.is_file():
        out.append(f"missing {excluded.name}")
    else:
        for x in csv.DictReader(open(excluded, encoding="utf-8")):
            if not x["reason"].strip():
                out.append(f"excluded without a reason: {x['image_id']}")
    return out


def main():
    p = problems()
    if p:
        print("final test integrity FAILED:\n  " + "\n  ".join(p))
        sys.exit(1)
    print("final test integrity OK")


if __name__ == "__main__":
    main()
