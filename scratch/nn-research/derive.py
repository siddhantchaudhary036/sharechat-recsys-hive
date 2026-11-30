# Derive compact per-row arrays (latent score, other dots, hour, emb-null) once, so later scripts stay light.
import numpy as np, sys
sys.path.insert(0, ".")
from common import *
u30 = col("feature30"); v46 = col("feature46")
f37, f53 = np.nan_to_num(col("feature37")), np.nan_to_num(col("feature53"))
np.save(f"{CACHE}/lat_30_46.npy", (np.einsum("nd,nd->n", u30, v46) + f37 + f53).astype(np.float32))
np.save(f"{CACHE}/dot_30_46.npy", np.einsum("nd,nd->n", u30, v46).astype(np.float32)); del u30, v46
u32 = col("feature32"); v43 = col("feature43")
np.save(f"{CACHE}/dot_32_43.npy", np.einsum("nd,nd->n", u32, v43).astype(np.float32)); del u32, v43
ts = col("feature1"); np.save(f"{CACHE}/hour.npy", (((ts // 1000 + 19800) % 86400) // 3600).astype(np.int8))
np.save(f"{CACHE}/unull.npy", (col("feature30_null") | col("feature32_null") | col("feature26_null")).astype(np.int8))
np.save(f"{CACHE}/vnull.npy", (col("feature46_null") | col("feature43_null") | col("feature40_null")).astype(np.int8))
print("ok")
