"""Rebuild the final submission (sub10, see README for its CV RMSE) from train.csv and test.csv.

    python src/pipeline.py --data data --out outputs            # full run, about 9 hours on 4 CPU cores
    python src/pipeline.py --data data --out outputs --only cat_d8_s42   # one model

Each model: 5-fold CV (KFold, shuffle, seed 42) -> out-of-fold predictions and the
best iteration per fold -> refit on all training data with 1.1 x the mean best
iteration -> test predictions. LightGBM seeds are averaged, then all models are
blended with non-negative least squares on the out-of-fold predictions.
"""
import argparse, json, os, time
import numpy as np, pandas as pd
import catboost as cb, lightgbm as lgb
from scipy.optimize import nnls
from sklearn.model_selection import KFold
from navapur_features import (clean, base_features, geometry, WORK_COLS, fit_residual, residuals, features_cat, features_lgb,
                              features_cat_v3, features_lgb_v3, features_cat_v4, features_lgb_v4, features_cat_v5, features_lgb_v5, add_real_riders,
                              features_v6, add_tracked_riders, POS_COLS,
                              add_true_restaurants, add_workload, add_drop_clusters)

CAT_COLS = ["partner", "pay", "veh", "cuisine", "rider_id", "rest_id", "drop_id", "rider2_id"]
MODELS = {
    # name: (family, learning rate, extra params, seed, feature version)
    "cat_d8_s42":    ("cat", 0.06, {}, 42, 1),
    "cat_d8_l2_s1":  ("cat", 0.06, {"l2_leaf_reg": 10}, 1, 1),
    "cat_d8_l2_s2":  ("cat", 0.06, {"l2_leaf_reg": 10}, 2, 1),
    "lgb_l15_s1":    ("lgb", 0.03, {}, 1, 1),
    "lgb_l15_s2":    ("lgb", 0.03, {}, 2, 1),
    "lgb_l15_s3":    ("lgb", 0.03, {}, 3, 1),
    "cat_v3_s1":     ("cat", 0.06, {"l2_leaf_reg": 10}, 1, 3),
    "cat_v3_s2":     ("cat", 0.06, {"l2_leaf_reg": 10}, 2, 3),
    "lgb_v3_s1":     ("lgb", 0.03, {}, 1, 3),
    "cat_v4_s1":     ("cat", 0.06, {"l2_leaf_reg": 10}, 1, 4),
    "cat_v4_s2":     ("cat", 0.06, {"l2_leaf_reg": 10}, 2, 4),
    "cat_v4_s3":     ("cat", 0.06, {"l2_leaf_reg": 10}, 3, 4),
    "cat_v4_raw":    ("cat", 0.06, {"l2_leaf_reg": 10}, 4, 4),   # raw minutes, not log
    "cat_v4_s5_raw": ("cat", 0.06, {"l2_leaf_reg": 10}, 5, 4),
    "lgb_v4_raw":    ("lgb", 0.03, {}, 1, 4),     # version 4 LightGBM learns raw minutes, not log
    "cat_v5_s1":     ("cat", 0.06, {"l2_leaf_reg": 10}, 1, 5),
    "cat_v5_s6_raw": ("cat", 0.06, {"l2_leaf_reg": 10}, 6, 5),
    "lgb_v5_raw":    ("lgb", 0.03, {}, 1, 5),
    "cat_v6_s1":     ("cat", 0.06, {"l2_leaf_reg": 10}, 1, 6),     # riders recovered by movement
    "cat_v6_s2_raw": ("cat", 0.06, {"l2_leaf_reg": 10}, 2, 6),
    "lgb_v6_raw":    ("lgb", 0.03, {}, 1, 6),
    "cat_v6n_s1":    ("cat", 0.06, {"l2_leaf_reg": 10}, 1, "6n"),  # same, without "similar trips"
    "cat_v6n_s2_raw": ("cat", 0.06, {"l2_leaf_reg": 10}, 2, "6n"),
    "lgb_v6n_raw":   ("lgb", 0.03, {}, 1, "6n"),
}


def fit_predict(family, lr, extra, seed, Xa, ya, Xb, yb=None, n=None, raw=False):
    """Train on log(minutes) (raw minutes if raw); returns predictions in minutes and the iteration count."""
    cats = [c for c in CAT_COLS if c in Xa.columns]
    f, inv = (lambda v: v.astype(float), lambda v: v) if raw else (np.log, np.exp)
    if family == "cat":
        p = dict(iterations=n or 30000, learning_rate=lr, depth=8, random_seed=seed, verbose=0, thread_count=4)
        p.update(extra)
        if yb is not None:
            p.update(od_type="Iter", od_wait=300)
        m = cb.CatBoostRegressor(**p)
        if yb is not None:
            m.fit(Xa, f(ya), cat_features=cats, eval_set=(Xb, f(yb)), use_best_model=True)
            return inv(m.predict(Xb)), m.get_best_iteration() + 1
        m.fit(Xa, f(ya), cat_features=cats)
        return inv(m.predict(Xb)), n
    m = lgb.LGBMRegressor(n_estimators=n or 30000, learning_rate=lr, num_leaves=15, min_child_samples=20,
                          max_bin=1023, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          verbose=-1, random_state=seed, **extra)
    if yb is not None:
        m.fit(Xa, f(ya), eval_set=[(Xb, f(yb))], callbacks=[lgb.early_stopping(300, verbose=False)])
        return inv(m.predict(Xb)), m.best_iteration_
    m.fit(Xa, f(ya))
    return inv(m.predict(Xb)), n


def build(family, q, hist, version=1, q_is_hist=False):
    if version in (6, "6n"):
        return features_v6(q, hist, q_is_hist, similar_trips=version == 6, ids=family == "cat")
    if version == 5:
        return (features_cat_v5 if family == "cat" else features_lgb_v5)(q, hist, q_is_hist)
    if version == 4:
        return (features_cat_v4 if family == "cat" else features_lgb_v4)(q, hist, q_is_hist)
    if version == 3:
        return features_cat_v3(q, hist) if family == "cat" else features_lgb_v3(q, hist)
    return features_cat(q, hist) if family == "cat" else features_lgb(q, hist)


def with_resid(rows):
    rows = rows.copy()
    rows["resid"] = residuals(rows, fit_residual(rows))
    return rows


def run_model(name, tr, te, out):
    family, lr, extra, seed, version = MODELS[name]
    raw = name.endswith("_raw")
    y = tr.delivery_minutes.values
    oof, its = np.zeros(len(tr)), []
    t0 = time.time()
    for f, (a, b) in enumerate(KFold(5, shuffle=True, random_state=42).split(tr)):
        hist = with_resid(tr.iloc[a])          # only fold-training orders feed the past-only features
        Xa = build(family, tr.iloc[a], hist, version, q_is_hist=True)
        Xb = build(family, tr.iloc[b], hist, version)
        oof[b], it = fit_predict(family, lr, extra, seed, Xa, y[a], Xb, y[b], raw=raw)
        its.append(it)
        print(f"  {name} fold {f}: rmse {np.sqrt(np.mean((oof[b]-y[b])**2)):.4f}, iters {it}", flush=True)
    cv = float(np.sqrt(np.mean((oof - y) ** 2)))
    n = int(np.mean(its) * 1.1)
    hist = with_resid(tr)
    pt, _ = fit_predict(family, lr, extra, seed, build(family, tr, hist, version, q_is_hist=True), y,
                        build(family, te, hist, version), None, n, raw=raw)
    np.save(os.path.join(out, f"oof_{name}.npy"), oof)
    np.save(os.path.join(out, f"test_{name}.npy"), pt)
    json.dump({"cv_rmse": cv, "fold_iters": its, "final_iters": n}, open(os.path.join(out, f"{name}.json"), "w"))
    print(f"{name}: CV RMSE {cv:.4f}, final iters {n}, {time.time()-t0:.0f}s", flush=True)


def stack_features(q, pred, riders):
    X = pd.concat([base_features(q), geometry(q)], axis=1)
    for c in WORK_COLS:
        X[c] = q[c].values
    X["pred"] = pred
    for c in POS_COLS:
        X[c] = q[c].values
    X["tid"] = pd.Categorical(q.k_tid.values, categories=riders)   # erratic riders get their own correction
    return X


def stack(tr, te, oof_pred, test_pred):
    """Second stage: LightGBM learns what the blend still gets wrong (mostly bicycles and
    long trips), from the order's own features plus the blend's prediction. Trained on
    out-of-fold blend predictions, so it never sees a prediction made with its own label."""
    y = tr.delivery_minutes.values
    e = y - oof_pred
    riders = sorted(set(tr.k_tid) | set(te.k_tid))
    Xa, Xt = stack_features(tr, oof_pred, riders), stack_features(te, test_pred, riders)
    corr, its = np.zeros(len(y)), []
    prm = dict(learning_rate=0.03, num_leaves=15, min_child_samples=200, cat_smooth=50, subsample=0.8, subsample_freq=1,
               colsample_bytree=0.8, verbose=-1, random_state=0)
    for a, b in KFold(5, shuffle=True, random_state=7).split(Xa):
        m = lgb.LGBMRegressor(n_estimators=5000, **prm)
        m.fit(Xa.iloc[a], e[a], eval_set=[(Xa.iloc[b], e[b])], callbacks=[lgb.early_stopping(200, verbose=False)])
        corr[b] = m.predict(Xa.iloc[b])
        its.append(m.best_iteration_)
    m = lgb.LGBMRegressor(n_estimators=int(np.mean(its) * 1.1), **prm).fit(Xa, e)
    cv2 = float(np.sqrt(np.mean((e - corr) ** 2)))
    return oof_pred + corr, test_pred + m.predict(Xt), cv2


def blend(tr, te, out, which="full"):
    """which: "full" uses every model except the 6n ones; "notrips" uses only models without the
    "similar trips" feature (versions 1, 3 and 6n)."""
    y = tr.delivery_minutes.values
    keep = (lambda v: v != "6n") if which == "full" else (lambda v: v in (1, 3, "6n"))
    use = [n for n in MODELS if keep(MODELS[n][4])]
    tag = "" if which == "full" else "_" + which
    ld = lambda p, n: np.load(os.path.join(out, f"{p}_{n}.npy"))
    lgbs = [n for n in MODELS if n.startswith("lgb_l15")]
    cols = {n: (ld("oof", n), ld("test", n)) for n in use if not n.startswith("lgb_l15")}
    cols["lgb_l15_avg"] = (np.mean([ld("oof", n) for n in lgbs], 0), np.mean([ld("test", n) for n in lgbs], 0))
    names = list(cols)
    O = np.column_stack([cols[n][0] for n in names])
    T = np.column_stack([cols[n][1] for n in names])
    w, _ = nnls(O, y)       # weights sum to about 1.014: also corrects the log-target's slight under-prediction
    cv = float(np.sqrt(np.mean((O @ w - y) ** 2)))
    po, pt, cv2 = stack(tr, te, O @ w, T @ w)
    p = np.clip(pt, y.min(), y.max())
    sub = pd.DataFrame({"id": te.id.values, "delivery_minutes": np.round(p, 3)})
    sub.to_csv(os.path.join(out, f"submission{tag}.csv"), index=False)
    json.dump({"weights": dict(zip(names, map(float, w))), "cv_rmse": cv, "cv_rmse_after_stack": cv2},
              open(os.path.join(out, f"blend{tag}.json"), "w"), indent=1)
    print(which, "blend weights", dict(zip(names, np.round(w, 4))), f"CV RMSE {cv:.4f}, after stacking {cv2:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--blend-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr = clean(pd.read_csv(os.path.join(a.data, "train.csv")))
    te = clean(pd.read_csv(os.path.join(a.data, "test.csv")))
    allrows = add_real_riders(add_drop_clusters(add_workload(add_true_restaurants(pd.concat([tr, te], ignore_index=True)))))
    tid_file = os.path.join(a.out, "tid.npy")       # rider recovery takes about 15 minutes, so it is cached
    if not os.path.exists(tid_file):
        from rider_tracker import recover_riders
        np.save(tid_file, recover_riders(allrows))
    allrows = add_tracked_riders(allrows, np.load(tid_file))
    tr, te = allrows.iloc[:len(tr)].reset_index(drop=True), allrows.iloc[len(tr):].reset_index(drop=True)
    if not a.blend_only:
        for name in (a.only or MODELS):
            run_model(name, tr, te, a.out)
    if not a.only:
        blend(tr, te, a.out, "full")
        blend(tr, te, a.out, "notrips")
