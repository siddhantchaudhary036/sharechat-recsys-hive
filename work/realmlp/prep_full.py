"""FULL-scheme matrices for a RealMLP full-train refit + test predictions (memmap, low RAM) -> out/realmlp/full/.
Same 797 columns / order / names as prep_v2.py, but every engineered block is the FULL scheme (statistics fit on all
1,537,638 train rows; out-of-block for train rows, whole-train for test rows), from bruno sid-sharechat feat/FULL/.
Categoricals: the same 8 low-card ID columns as V2 (names from out/realmlp/v2/meta.json), coded by train-wide frequency
rank (counts only, train rows only); test values unseen in train -> 0. NaN is left as is (the trainer fills it with
train medians). Test row order = cache te_* order; te_id.npy gives the ids."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / "out/realmlp/fullsrc", ROOT / "out/realmlp/full"
clean = lambda s: s.replace("[", "(").replace("]", ")").replace("<", "lt")


def build(part, M, v2meta):
    n = M["n_tr"] if part == "tr" else M["n_te"]
    num = np.load(SRC / f"{part}_num.npy", mmap_mode="r") if part == "te" else np.load(ROOT / "out/sid/tr_num.npy", mmap_mode="r")
    tms = np.load(SRC / f"{part}_tms.npy") if part == "te" else np.load(ROOT / "out/sid/tr_tms.npy")
    en = np.load(SRC / f"{part}_embnull.npy") if part == "te" else np.load(ROOT / "out/sid/tr_embnull.npy")
    L = M["LIST"]
    parts = [("num", list(M["NUM"]), num),
             ("hour", ["hour"], ((((tms // 1000) % 86400) / 3600).astype(np.float32))[:, None]),
             ("embnull", ["u_emb_null", "v_emb_null"], np.column_stack([
                 en[:, [L.index(f"feature{i}") for i in range(26, 33)]].any(1),
                 en[:, [L.index(f"feature{i}") for i in range(40, 47)]].any(1)]).astype(np.float32))]
    for b in ["emb_cross", "latent", "emb_pca"]:
        j = json.loads((SRC / f"{b}.json").read_text()); A = np.load(SRC / f"{b}_{part}.npy", mmap_mode="r")
        assert A.shape == (n, j["n"]), (b, part, A.shape); parts.append((b, j["names"], A))
    names = [clean(x) for _, nm, _ in parts for x in nm]
    assert names == v2meta["num_names"], "column order differs from the V2 matrix"
    X = np.lib.format.open_memmap(OUT / f"X_{part}.npy", mode="w+", dtype=np.float32, shape=(n, len(names)))
    off = 0
    for p, nm, A in parts:
        for lo in range(0, n, 200_000):
            X[lo:lo + 200_000, off:off + len(nm)] = A[lo:lo + 200_000]
        off += len(nm)
    X.flush(); print(part, X.shape, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M = json.loads((ROOT / "out/realmlp/blocks/meta.json").read_text())
    v2 = json.loads((ROOT / "out/realmlp/v2/meta.json").read_text())
    build("tr", M, v2); build("te", M, v2)
    cj = json.loads((SRC / "cat_codes_usable.json").read_text())
    Ctr = np.load(SRC / "cat_codes_usable_tr.npy"); Cte = np.load(SRC / "cat_codes_usable_te.npy")
    ctr, cte, levels = [], [], {}
    for c in v2["cat_names"]:
        j = [clean(x) for x in cj["names"]].index(c)
        vt = np.nan_to_num(Ctr[:, j], nan=-1).astype(np.int64); ve = np.nan_to_num(Cte[:, j], nan=-1).astype(np.int64)
        vals, cnt = np.unique(vt[vt >= 0], return_counts=True)
        order = vals[np.argsort(-cnt, kind="stable")]; lut = np.zeros(int(max(vt.max(), ve.max())) + 2, np.int16)
        lut[order] = np.arange(1, len(order) + 1)
        ctr.append(lut[np.where(vt < 0, -1, vt)]); cte.append(lut[np.where(ve < 0, -1, ve)])
        levels[c] = max(len(order) + 1, v2["cat_levels"][c])
    np.save(OUT / "C_tr.npy", np.column_stack(ctr).astype(np.int16)); np.save(OUT / "C_te.npy", np.column_stack(cte).astype(np.int16))
    y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); np.save(OUT / "y.npy", y)
    ids = np.load(SRC / "te_id.npy", allow_pickle=True); np.save(OUT / "te_id.npy", ids)
    meta = dict(n_tr=M["n_tr"], n_te=M["n_te"], num_names=v2["num_names"], cat_names=v2["cat_names"], cat_levels=levels)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print("cats", levels, "ids", ids.shape, ids[:3])


if __name__ == "__main__":
    main()
