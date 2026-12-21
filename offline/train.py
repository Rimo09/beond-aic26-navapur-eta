"""Train the final models on train.csv and save them to models/.
Usage:  python train.py --data path/to/folder_with_train_csv
Takes about 20 minutes on a 4-core laptop."""
import argparse, json, os, time
import numpy as np, pandas as pd
import catboost as cb, lightgbm as lgb
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from navapur_features import clean, fit_residual, residuals, features_cat, features_lgb

CAT_ITERS, CAT_LR = 8432, 0.06      # 1.1 x mean best iteration in 5-fold CV
LGB_ITERS, LGB_LR = 6622, 0.03
W_CAT, W_LGB = 0.7933, 0.2210       # non-negative least squares on out-of-fold predictions
SEED = 42

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=".")
ap.add_argument("--out", default="models")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
tr = clean(pd.read_csv(os.path.join(a.data, "train.csv")))
coefs = fit_residual(tr)
tr["resid"] = residuals(tr, coefs)
y = np.log(tr.delivery_minutes.values)

t0 = time.time()
Xl = features_lgb(tr, tr)
m = lgb.LGBMRegressor(n_estimators=LGB_ITERS, learning_rate=LGB_LR, num_leaves=63, min_child_samples=40,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=SEED)
m.fit(Xl, y)
m.booster_.save_model(os.path.join(a.out, "lgb.txt"))
print(f"LightGBM trained in {time.time()-t0:.0f}s", flush=True)

t0 = time.time()
Xc = features_cat(tr, tr)
cats = ["partner", "pay", "veh", "cuisine", "rider_id", "rest_id"]
c = cb.CatBoostRegressor(iterations=CAT_ITERS, learning_rate=CAT_LR, depth=8, random_seed=SEED,
                         verbose=500, thread_count=-1)
c.fit(Xc, y, cat_features=cats)
c.save_model(os.path.join(a.out, "cat.cbm"))
print(f"CatBoost trained in {time.time()-t0:.0f}s", flush=True)

hist = tr[["k_rider", "k_rest3", "k_date", "tmin", "delivery_minutes", "resid"]]
hist.to_csv(os.path.join(a.out, "history.csv.gz"), index=False)
json.dump({"w_cat": W_CAT, "w_lgb": W_LGB, "clip": [float(tr.delivery_minutes.min()),
           float(tr.delivery_minutes.max())], "lgb_features": list(Xl.columns),
           "cat_features": list(Xc.columns)}, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
print("Saved models to", a.out)
