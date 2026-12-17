"""Final test list (final_test/PREREG.md): run after the user has cleaned test_holdout_open_once, before any scoring.

    python experiments/vegetable_expansion/greenonion_condition/build_user_lists.py D:/AI/green_onion_dataset/green_onion_dataset/final_dataset   (rebuild user_lists.csv first)
    python experiments/vegetable_expansion/greenonion_condition/final_test/make_list.py

Writes test_photos.csv (path, sha256, condition, group) from the test rows of user_lists.csv, and excluded.csv
(image_id, condition, reason, by) for every photo of manifest_test_holdout.csv that is not in the list. Reasons come
from user_dataset_review.csv, or from reasons.csv (image_id, reason) that records what the user said; a missing
reason is left empty and check.py then refuses to score. Paths are relative to D:/AI.
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
GC = HERE.parent
DATASET = Path("D:/AI/green_onion_dataset/green_onion_dataset/final_dataset")
USER = "green_onion_dataset/green_onion_dataset/final_dataset/"


def main():
    test = [r for r in csv.DictReader(open(GC / "user_lists.csv", encoding="utf-8")) if r["split"] == "test"]
    rows = [{"path": USER + r["file"], "sha256": r["sha256"], "condition": "spoiled" if r["condition"] == "spoiled" else "fresh",
             "group": "u:" + r["source_id"]} for r in test]
    with open(HERE / "test_photos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "sha256", "condition", "group"])
        w.writeheader()
        w.writerows(rows)
    kept = {r["image_id"] for r in test}
    review = {r["image_id"]: r["reason"] for r in csv.DictReader(open(GC / "user_dataset_review.csv", encoding="utf-8"))}
    said = {}
    if (HERE / "reasons.csv").is_file():
        said = {r["image_id"]: r["reason"] for r in csv.DictReader(open(HERE / "reasons.csv", encoding="utf-8"))}
    out = []
    for r in csv.DictReader(open(DATASET / "manifest_test_holdout.csv", encoding="utf-8-sig")):
        if r["image_id"] in kept:
            continue
        cond = "spoiled" if "SPOILED" in r["image_id"] else "fresh"
        if r["image_id"] in review:
            out.append({"image_id": r["image_id"], "condition": cond, "reason": review[r["image_id"]], "by": "user_dataset_review.csv"})
        else:
            out.append({"image_id": r["image_id"], "condition": cond, "reason": said.get(r["image_id"], ""), "by": "user (deleted)"})
    with open(HERE / "excluded.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "condition", "reason", "by"])
        w.writeheader()
        w.writerows(out)
    n = lambda c: sum(r["condition"] == c for r in rows)  # noqa: E731
    print(f"test list: spoiled {n('spoiled')}, fresh {n('fresh')}, sources {len({r['group'] for r in rows})}; "
          f"excluded {len(out)} ({sum(not r['reason'] for r in out)} without a reason)")


if __name__ == "__main__":
    main()
