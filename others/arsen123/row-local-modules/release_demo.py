"""Deterministic synthetic API illustration; no data access and no model fitting."""
import numpy as np
import pandas as pd
import pyarrow as pa
from row_features import transform,EMB,CAT

def run():
    rng=np.random.default_rng(9);n=4
    numeric=['feature3']+[f'feature{i}' for i in list(range(33,40))+list(range(47,623))]
    data={c:pa.array(rng.normal(size=n).astype(np.float32)) for c in numeric}
    for i in [57,58,59]:data[f'feature{i}']=pa.array(np.full(n,946684800.0 if i!=59 else 946684800000.0))
    for i in EMB:data[f'feature{i}']=pa.array(rng.normal(0,.2,(n,32)).tolist(),type=pa.list_(pa.float32()))
    maps={f'feature{i}':{'synthetic_a':0} for i in CAT}
    for c in maps:data[c]=pa.array(['synthetic_a']*n)
    data['feature1']=pa.array(pd.date_range('2000-01-02',periods=n,freq='h'),type=pa.timestamp('ms'))
    t=pa.table(data);X,names,_=transform(t,numeric,maps)
    one,_,_=transform(t.slice(0,1),numeric,maps)
    np.testing.assert_allclose(X[0],one[0],equal_nan=True,rtol=1e-6)
    age=float(X[0,names.index('age_58_days')]);assert age==1.0
    dot=float(X[0,names.index('dot_30_46')]);latent=float(X[0,names.index('latent_30_46')])
    # This toy scoring rule illustrates an input->decision API, not fitted accuracy.
    score=float(1/(1+np.exp(-latent)))
    return dict(input_kind='synthetic, not competition data',timestamp='2000-01-02 00:00',
                source_epoch_seconds=946684800,age_days=age,dot_30_46=dot,
                latent_score=latent,illustrative_sigmoid_score=score,
                illustrative_decision='above 0.5' if score>.5 else 'below 0.5',row_invariance='passed')
