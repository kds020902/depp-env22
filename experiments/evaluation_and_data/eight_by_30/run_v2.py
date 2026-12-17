"""8 x 30, second list: onions and green onions topped up with newly collected photos; TV-13 vs TV-14 on the same photos.

    python experiments/evaluation_and_data/eight_by_30/run_v2.py --list     # write list_v2.csv (commit it before scoring)
    python experiments/evaluation_and_data/eight_by_30/run_v2.py --score    # score TV-13 and TV-14 on list_v2.csv -> result_v2.json

- cucumber, potato, tomato, bell pepper, carrot, sweet potato: the same development photos as run.py (seed 0).
- onion: all 5 development rotten + 6 new rotten (onion_rotten.csv, label review) + 19 development fresh (seed 0).
  The fresh/rotten mix differs from run.py, so the onion row is not comparable with the first table.
- green onion: 14 development fresh (seed 0) + 1 new fresh, 4 new spoiled (field disease, greenonion.csv)
  + 11 final-test spoiled (seed 0; the final test was already scored once, so a re-use). TV-14 never trained on any of them.
New photos: D:/AI/eight_by_30_collection (onion and green onion reviews), features made with
features_from_folder.py (onion_features.npz, go_features.npz). Development data: optimistic, not a blind test.
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
COL = Path("D:/AI/eight_by_30_collection")
FT = REPO / "experiments/vegetable_expansion/greenonion_condition/final_test"
sys.path.insert(0, str(REPO / "tools")); sys.path.insert(0, str(REPO / "src"))
from compare_on_dev import development_sets  # noqa: E402
from decision import decide, held_back  # noqa: E402
from labels import CLASS_NAMES  # noqa: E402

TV13 = (COL / "tv13_model.pth", "d4bbed837df3be40722bfb725aea52bfd6b43fbcf8710e60378c7c3041beda4b")
SPECIES = ["cucumber", "potato", "tomato", "bellpepper", "carrot", "onion", "sweetpotato", "greenonion"]


def pools():
    """name -> (b, X, ids) for every source a row of the list can point to."""
    out, dev_b, dev_X, dev_y = {}, [], [], []
    for name, (b, X, y) in development_sets().items():
        if y is not None:
            dev_b.append(b.numpy()); dev_X.append(X.numpy()); dev_y += y
    out["dev"] = (np.concatenate(dev_b), np.concatenate(dev_X), np.array(dev_y))
    for key, f in (("new_onion", COL / "onion_features.npz"), ("new_go", COL / "go_features.npz"), ("final_test", FT / "features.npz")):
        d = np.load(f)
        out[key] = (d["b"], d["X"], np.array([str(i) for i in d["ids"]]))
    return out


def make_list():
    P = pools()
    y = P["dev"][2]
    # run.py's draw: one generator over species in class order, with the user's spoiled green onions in the pool;
    # reproduce it for the six unchanged vegetables by drawing exactly as run.py did
    g = np.load(REPO / "experiments/vegetable_expansion/greenonion_condition/trial3/features.npz")
    trows = list(csv.DictReader(open(REPO / "experiments/vegetable_expansion/greenonion_condition/trial3/photos.csv", encoding="utf-8")))
    n_user_sp = sum(r["condition"] == "spoiled" and r["origin"].startswith("user") for r in trows)
    y_run = np.concatenate([y, np.array(["greenonion_rotten"] * n_user_sp)])
    rng = np.random.default_rng(0)
    rows = []
    for s in SPECIES:
        fr, ro = np.where(y_run == s + "_fresh")[0], np.where(y_run == s + "_rotten")[0]
        nr = min(15, len(ro)); nf = min(30 - nr, len(fr)); nr = 30 - nf
        sel_f, sel_r = rng.choice(fr, nf, replace=False), rng.choice(ro, nr, replace=False)
        if s not in ("onion", "greenonion"):
            rows += [{"source": "dev", "key": str(int(i)), "label": y_run[i]} for i in list(sel_f) + list(sel_r)]
    r2 = np.random.default_rng(0)
    on_r = np.where(y == "onion_rotten")[0]
    rows += [{"source": "dev", "key": str(int(i)), "label": "onion_rotten"} for i in on_r]
    rows += [{"source": "new_onion", "key": k, "label": "onion_rotten"} for k in P["new_onion"][2]]
    rows += [{"source": "dev", "key": str(int(i)), "label": "onion_fresh"} for i in r2.choice(np.where(y == "onion_fresh")[0], 19, replace=False)]
    rows += [{"source": "dev", "key": str(int(i)), "label": "greenonion_fresh"} for i in r2.choice(np.where(y == "greenonion_fresh")[0], 14, replace=False)]
    labels_new_go = {"images_go/go_01.jpg": "greenonion_fresh"}
    rows += [{"source": "new_go", "key": k, "label": labels_new_go.get(k, "greenonion_rotten")} for k in P["new_go"][2]]
    ft = list(csv.DictReader(open(FT / "test_photos.csv", encoding="utf-8")))
    sp = [r["path"] for r in ft if r["condition"] == "spoiled"]
    rows += [{"source": "final_test", "key": k, "label": "greenonion_rotten"} for k in r2.choice(sp, 11, replace=False)]
    counts = {s: sum(r["label"].startswith(s + "_") for r in rows) for s in SPECIES}
    assert all(v == 30 for v in counts.values()), counts
    with open(HERE / "list_v2.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source", "key", "label"]); w.writeheader(); w.writerows(rows)
    print("wrote list_v2.csv", counts)


def score():
    P = pools()
    rows = list(csv.DictReader(open(HERE / "list_v2.csv", encoding="utf-8")))
    index = {k: {str(i): n for n, i in enumerate(v[2])} for k, v in P.items() if k != "dev"}
    B, XX = [], []
    for r in rows:
        b, X, ids = P[r["source"]]
        n = int(r["key"]) if r["source"] == "dev" else index[r["source"]][r["key"]]
        if r["source"] == "dev":
            assert ids[n] == r["label"], (r, ids[n])
        B.append(b[n]); XX.append(X[n])
    B, XX = torch.tensor(np.array(B, np.float32)), torch.tensor(np.array(XX, np.float32))
    truth = np.array([r["label"] for r in rows])
    assert hashlib.sha256(TV13[0].read_bytes()).hexdigest() == TV13[1], "TV-13 checkpoint differs"
    out = {}
    for name, path in (("TV-13", TV13[0]), ("TV-14", REPO / "model.pth")):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["version"] == name, (name, ck["version"])
        a = decide(B, ck, XX); hb = held_back(a).numpy(); unk = a.unknown.numpy()
        ans = np.array(["unknown" if u else CLASS_NAMES[int(i)] for u, i in zip(unk, a.index)])
        full = ans == truth
        per = {}
        for s in SPECIES:
            m = np.array([t.startswith(s + "_") for t in truth])
            kind = np.array([x.startswith(s + "_") for x in ans]) & m
            per[s] = {"fresh/rotten": [int((truth[m] == s + "_fresh").sum()), int((truth[m] == s + "_rotten").sum())],
                      "kind_right": int(kind.sum()), "kind_and_condition_right": int(full[m].sum()),
                      "turned_away": int(unk[m].sum()), "held_back": int(hb[m].sum()),
                      "shown": int((~hb & ~unk)[m].sum()), "shown_right": int((full & ~hb & ~unk)[m].sum())}
        tot = {k: sum(v[k] for v in per.values()) for k in ("kind_right", "kind_and_condition_right", "turned_away", "held_back", "shown", "shown_right")}
        out[name] = {"per_species": per, "total": tot}
    (HERE / "result_v2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for s in SPECIES:
        print(s, {n: (out[n]["per_species"][s]["kind_right"], out[n]["per_species"][s]["kind_and_condition_right"],
                      out[n]["per_species"][s]["held_back"], f'{out[n]["per_species"][s]["shown_right"]}/{out[n]["per_species"][s]["shown"]}') for n in out})
    print({n: out[n]["total"] for n in out})


if __name__ == "__main__":
    {"--list": make_list, "--score": score}[sys.argv[1]]()
