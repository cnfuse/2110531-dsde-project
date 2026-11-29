import numpy as np, lightgbm as lgb, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score
from src.analysis import density_model as dm
df = dm.training_table()
T = ["hour", "is_weekend", "precipitation"]
sets = {
 "time_only": T,
 "all (current)": dm.FEATURES,
 "no_length": [f for f in dm.FEATURES if f != "length"],
 "road_core": T + ["highway_rank", "lanes", "betweenness", "dist_center_km", "oneway"],
 "road_core+hour_x_rank": T + ["highway_rank", "lanes", "betweenness", "dist_center_km", "oneway"],
}
base = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
strong = dict(base, num_leaves=7, min_child_samples=200, n_estimators=300)
for pname, params in [("base", base), ("strong_reg", strong)]:
  for name, F in sets.items():
    if name.endswith("hour_x_rank") and pname=="base": continue
    sc=[]
    for tr, te in GroupKFold(5).split(df, groups=df.camera_id):
        a, b = df.iloc[tr], df.iloc[te]
        m = lgb.LGBMRegressor(random_state=42, **params).fit(dm._cast(a[F]), a.ci)
        p = m.predict(dm._cast(b[F])); sc.append((mean_absolute_error(b.ci, p), r2_score(b.ci, p)))
    s=np.array(sc); print(f"{pname:10s} {name:22s} MAE {s[:,0].mean():.3f}  R2 {s[:,1].mean():.3f} ± {s[:,1].std():.3f}")
