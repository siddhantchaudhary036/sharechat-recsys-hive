"""Shared CPU loaders for the drift path. Features = sid cache numeric block (584 cols) + the 49 user x video embedding
dots (emb_cross, as in the XGB champion). Train rows are in time order; hours are measured from the first train row."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "out/sid"
ART = json.loads((C / "eda_artifacts.json").read_text())
NUM = ART["NUM_COLS"]; LIST = ART["LIST_COLS"]
UI = [LIST.index(f"feature{i}") for i in range(26, 33)]; VI = [LIST.index(f"feature{i}") for i in range(40, 47)]
NAMES = NUM + [f"xdot_u{p}_v{q}" for p in range(7) for q in range(7)]
y = np.load(C / "y.npy").astype(np.int8); N = len(y)
_tr = dict(num=np.load(C / "tr_num.npy", mmap_mode="r"), emb=np.load(C / "tr_emb.npy", mmap_mode="r"))
_te = dict(num=np.load(C / "te_num.npy", mmap_mode="r"), emb=np.load(C / "te_emb.npy", mmap_mode="r"))
T0 = int(np.load(C / "tr_tms.npy")[0])
H_TR = (np.load(C / "tr_tms.npy") - T0) / 3.6e6            # hours, train  (0 .. 72)
H_TE = (np.load(C / "te_tms.npy") - T0) / 3.6e6            # hours, test sample (72 .. 150)
START = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}


def feats(rows, part="tr", chunk=200_000):
    """float32 [len(rows), 633] for sorted row indices of the train (part='tr') or the 250k test sample ('te')."""
    src = _tr if part == "tr" else _te; rows = np.asarray(rows); out = np.empty((len(rows), len(NAMES)), np.float32)
    for i in range(0, len(rows), chunk):
        r = rows[i:i + chunk]; out[i:i + len(r), :len(NUM)] = src["num"][r]
        E = np.asarray(src["emb"][r], dtype=np.float32); E = np.nan_to_num(E)
        out[i:i + len(r), len(NUM):] = np.stack([(E[:, UI[p] * 32:(UI[p] + 1) * 32] * E[:, VI[q] * 32:(VI[q] + 1) * 32]).sum(1)
                                                 for p in range(7) for q in range(7)], 1)
    return out


def sample(mask, n, seed=0):
    idx = np.flatnonzero(mask); rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, min(n, len(idx)), replace=False))
