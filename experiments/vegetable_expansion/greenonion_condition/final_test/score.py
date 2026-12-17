"""Score the final test once (final_test/PREREG.md): TV-13 vs the trial 3 candidate on test_photos.csv.

    python experiments/vegetable_expansion/greenonion_condition/final_test/score.py --once

Refuses without --once, if result.json already exists, or if check.py finds any problem. Writes result.json.
Counts include photos held back (decision.held_back, probability < 0.9) unless the field says "shown".
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check import CANDIDATE, REPO, problems  # noqa: E402
sys.path.insert(0, str(REPO / "src"))
from decision import decide, held_back  # noqa: E402

GO_FRESH, GO_ROTTEN = 14, 15


def counts(ck, b, X, cond):
    a = decide(torch.tensor(b), ck, torch.tensor(X))
    p, unk, hb = a.index.numpy(), a.unknown.numpy(), held_back(a).numpy()
    green = (p // 2 == 7) & ~unk
    out = {}
    for c, want in (("spoiled", GO_ROTTEN), ("fresh", GO_FRESH)):
        m = cond == c
        right = green & (p == want)
        out[c] = {"n": int(m.sum()), "turned_away": int(unk[m].sum()), "held_back": int(hb[m].sum()),
                  "recognised": int(green[m].sum()), "condition_right": int(right[m].sum()),
                  "shown_condition_right": int((right & ~hb)[m].sum())}
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 3), round(c + h, 3)]


def main():
    if "--once" not in sys.argv:
        sys.exit("refusing: pass --once (the final test is scored once)")
    if (HERE / "result.json").exists():
        sys.exit("refusing: result.json exists, the final test was already scored")
    bad = problems()
    if bad:
        sys.exit("final test integrity FAILED:\n  " + "\n  ".join(bad))
    rows = list(csv.DictReader(open(HERE / "test_photos.csv", encoding="utf-8")))
    f = np.load(HERE / "features.npz")
    X, b = f["X"].astype(np.float32), f["b"].astype(np.float32)
    cond = np.array([r["condition"] for r in rows])
    load = lambda p: torch.load(p, map_location="cpu", weights_only=True)  # noqa: E731
    t = counts(load(REPO / "model.pth"), b, X, cond)
    c = counts(load(CANDIDATE), b, X, cond)
    out = {"n_photos": len(rows), "n_sources": len({r["group"] for r in rows}), "TV-13": t, "C": c}
    rate = lambda s: (s["condition_right"] / s["recognised"]) if s["recognised"] else None  # noqa: E731
    gate = lambda r: r is not None and r >= 0.6  # noqa: E731  (an empty denominator fails)
    for key, s in (("F1", "spoiled"), ("F2", "fresh")):
        out[key] = {"rate": rate(c[s]), "ci95": wilson(c[s]["condition_right"], c[s]["recognised"]), "pass": gate(rate(c[s]))}
    out["F3"] = {"TV-13": t["spoiled"]["recognised"], "C": c["spoiled"]["recognised"],
                 "pass": c["spoiled"]["n"] > 0 and c["spoiled"]["recognised"] >= t["spoiled"]["recognised"]}
    out["shown_rate"] = {s: {name: (v[s]["shown_condition_right"] / v[s]["n"] if v[s]["n"] else None) for name, v in (("TV-13", t), ("C", c))}
                         for s in ("spoiled", "fresh")}
    out["candidate_qualifies"] = out["F1"]["pass"] and out["F2"]["pass"] and out["F3"]["pass"]
    (HERE / "result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
