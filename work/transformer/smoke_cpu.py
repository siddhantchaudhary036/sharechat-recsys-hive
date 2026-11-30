"""CPU smoke test of the transformer path on a small slice of the real train parquet (no Modal, no GPU).
Builds a mini-cache with the same layout as the Modal volume (mirrors sid's build_cache + nn-pipeline build_extra),
points tf_data at it, then runs _prepare, the tokenizer and a few training steps of each mode.
Usage (from work/transformer/):  python smoke_cpu.py <scratch_dir> [n_rows]
"""
import os, sys, json, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SCR = sys.argv[1]; NROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 60_000
TR = os.path.join(ROOT, "data", "sharechat", "train.parquet")


def build_mini_cache():
    if os.path.exists(f"{SCR}/cache/meta.json"):
        return
    os.makedirs(f"{SCR}/cache", exist_ok=True); os.makedirs(f"{SCR}/nn/cache", exist_ok=True)
    pf = pq.ParquetFile(TR)
    types = {f.name: str(f.type) for f in pf.schema_arrow}
    LIST = [c for c, t in types.items() if t.startswith("list")]
    STR = [c for c, t in types.items() if t == "string" and c != "request_id"]
    NUM = [c for c in types if c not in LIST + STR + ["request_id", "watched", "feature1"]]
    cols = [c for c in types if c != "request_id"]                    # request_id never read
    parts, n = [], 0
    for i in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(i, columns=cols); parts.append(t); n += t.num_rows
        if n >= NROWS:
            break
    t = pa.concat_tables(parts).slice(0, NROWS)
    f32 = lambda c: pc.cast(t[c], pa.float64()).to_numpy(zero_copy_only=False).astype(np.float32)
    Xn = np.column_stack([f32(c) for c in NUM])
    Xe = np.zeros((NROWS, 32 * len(LIST)), np.float32); En = np.zeros((NROWS, len(LIST)), bool)
    for j, c in enumerate(LIST):
        col = t[c].combine_chunks(); nl = col.is_null().to_numpy(zero_copy_only=False)
        flat = pc.list_flatten(col).to_numpy(zero_copy_only=False).astype(np.float32)
        Xe[~nl, j * 32:(j + 1) * 32] = flat.reshape(-1, 32); En[:, j] = nl
    codes = np.column_stack([pd.factorize(t[c].to_pandas())[0] for c in STR]).astype(np.int32)
    np.save(f"{SCR}/cache/tr_num.npy", Xn); np.save(f"{SCR}/cache/tr_emb.npy", Xe)
    np.save(f"{SCR}/cache/tr_embnull.npy", En); np.save(f"{SCR}/cache/tr_codes.npy", codes)
    np.save(f"{SCR}/cache/y.npy", t["watched"].to_numpy().astype(np.float32))
    now = pc.cast(t["feature1"], pa.int64()).to_numpy().astype(np.float64) / 1000.0
    ep = lambda c: (lambda v: np.where(v > 1e11, v / 1000.0, v))(pc.cast(t[c], pa.float64()).to_numpy(zero_copy_only=False))
    e57, e58, e59 = ep("feature57"), ep("feature58"), ep("feature59")
    np.save(f"{SCR}/nn/cache/tr_time.npy", np.column_stack([(now - e57) / 86400, (now - e58) / 86400,
                                                             (now - e59) / 86400, e58 - e59]).astype(np.float32))
    json.dump(dict(NUM=NUM, STR=STR, LIST=LIST, n_tr=NROWS, n_te=0,
                   num_is_int=[types[c].startswith("int") for c in NUM]), open(f"{SCR}/cache/meta.json", "w"))
    print("mini cache", Xn.shape, Xe.shape, codes.shape, "pos rate", float(t["watched"].to_numpy().mean()), flush=True)


def main():
    t0 = time.time(); build_mini_cache(); print(f"cache {time.time()-t0:.0f}s", flush=True)
    sys.path.insert(0, HERE)
    import tf_data
    from tf_model import make_groups
    from tf_train import DEFAULT, run_seed, to_device, predict, auc
    tf_data.V = SCR; tf_data.OUT = f"{SCR}/nn"
    F = int(NROWS * 0.7); tf_data.SCHEMES["SMK"] = F
    cfg = {**DEFAULT}
    D = tf_data._prepare(F, cfg, "tr")
    print("prepared X", D["X"].shape, "Emb", D["Emb"].shape, "cats", D["cats"].shape, "card", D["card"])
    groups, labels = make_groups(D["names"], cfg["group_size"])
    assert sorted(j for g in groups for j in g) == list(range(len(D["names"]))), "every column in exactly one token"
    print(len(groups), "numeric tokens; sizes", [len(g) for g in groups])
    print("labels", labels)
    y = np.load(f"{SCR}/cache/y.npy"); G = to_device(D, y, "cpu")
    fit, va = np.arange(F), np.arange(F, NROWS); yv = y[va]
    tiny = dict(d=32, layers=2, heads=4, ff=64, head_hidden=32, proj_dim=16, batch=1024, warmup=20, warmup_ft=5,
                epochs_joint=2, epochs_ft=1, epochs_sup=2, patience_joint=5, patience_ft=5, patience_sup=5,
                attn_dropout=False)                      # CPU attention-dropout RNG is ~1 s/call; on in GPU runs
    for nm, extra in [("ssl_ple", {}), ("sup_only", dict(ssl=False)), ("ssl_bin_paper", dict(num_enc="bin",
                      view1_ops=("fc", "ep", "mp"), sup_both=True))]:
        c = {**cfg, **tiny, **extra}; t1 = time.time()
        r, pv, model = run_seed(D, G, fit, c, 0, va, yv, dev="cpu", tag=nm)
        gva = torch.from_numpy(va)
        p2 = predict(model, G, gva.flip(0), "cpu")[::-1]
        p_now = predict(model, G, gva, "cpu")
        assert np.allclose(p2, p_now, atol=1e-5), "row-order dependence"
        assert np.isfinite(pv).all()
        print(f"== {nm}: best {r['best']} auc {r['auc']:.4f} tokens {r['n_tokens']} params {r['n_params']:,} "
              f"{time.time()-t1:.0f}s | losses " + str([(h['phase'], round(h['bce'], 4), round(h['con'], 3)) for h in r['hist']]),
              flush=True)
    print(f"SMOKE OK in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
