"""Rebuild the submission from train.csv and test.csv.

    python src/train_city.py --data data --out outputs

1. Clean the data and recover restaurants, buildings and riders (navapur_features.py, rider_tracker.py).
2. Learn the river and its bridges from the training delivery times (city_equation.py).
3. 5-fold CV (KFold, shuffle, seed 42). In every fold the city equation is fitted on the fold's training orders, and
   tree models learn what it still misses. Training rows get the equation's prediction out-of-fold (inner 5 folds),
   so no order ever sees its own delivery time.
4. Refit on all training orders with 1.1 x the mean best iteration, then blend with non-negative least squares.

Steps are cached in --out, so an interrupted run continues where it stopped. The river map comes from
src/river_map_reference.json; --new-map learns it again.
"""
import argparse, json, os, shutil, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"        # before numpy loads: several threads add numbers in varying order, which changes the last digits
if "past" in sys.argv:              # and plain instructions that every processor has, so that Intel, AMD and AVX-512 machines round alike
    os.environ.update(OPENBLAS_CORETYPE="Prescott", NPY_DISABLE_CPU_FEATURES="X86_V3 X86_V4 AVX512_ICL AVX512_SPR")
import numpy as np, pandas as pd
import catboost as cb, lightgbm as lgb
from joblib import Parallel, delayed
from scipy.optimize import nnls
from sklearn.model_selection import KFold
from navapur_features import (clean, add_real_riders, add_drop_clusters, add_workload, add_true_restaurants,
                              add_tracked_riders, features_v7, fit_residual, residuals)
from city_equation import City, find_river
from rider_speed import recover_with_speed, other_splits

MODELS = {              # name: (family, target, seed, tree size)
    "cat_res_s1": ("cat", "res", 1, 6),         # minutes missed by the equation
    "cat_ratio_s2": ("cat", "ratio", 2, 6),     # share missed by the equation
    "lgb_res_s1": ("lgb", "res", 1, 31),
    "lgb_ratio_s2": ("lgb", "ratio", 2, 15),
}
# What find_river gave on the computer that made version 7. Processors round the last digits differently, and the search can
# then settle on a slightly different river, so the map is kept here. --new-map learns it again.
SAVED_MAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "river_map_reference.json")
DATE_COLS = ["doy", "dom"]      # dropped: with them, trees could learn one day's slowness from that day's later orders
ROUTE_COLS = ["path", "cross", "detour", "bridge", "side_a", "side_b"]
SPLIT_BY_INPUTS_ONLY = False    # --riders inputs: group riders from input columns alone, never from delivery times
PAST_ONLY = False              # --riders past: like speed, but an order's rider never depends on minutes that became known after it was placed
rmse = lambda p, y: float(np.sqrt(np.mean((p - y) ** 2)))


def load(data, out):
    tr, te = [clean(pd.read_csv(os.path.join(data, f))) for f in ("train.csv", "test.csv")]
    te["delivery_minutes"] = np.nan
    d = add_real_riders(add_drop_clusters(add_workload(add_true_restaurants(pd.concat([tr, te], ignore_index=True)))))
    f = os.path.join(out, "tid.npy")
    if not os.path.exists(f):
        from rider_tracker import recover_riders
        np.save(f, recover_riders(d))
    return add_tracked_riders(d, np.load(f, allow_pickle=True)).reset_index(drop=True), len(tr)


def split_riders(d, m, a, y, f):
    """Sharpen the rider split with the delivery times of training rows a (never those of the other rows)."""
    if SPLIT_BY_INPUTS_ONLY:
        return d
    if not os.path.exists(f):
        minutes = np.full(len(d), np.nan)
        minutes[a] = y[a]
        for starts, shuffles in ((1, 0), (2, 6)):          # a quick round, then a careful one with the better equation
            ride, base = City(d, m).fit(a, y[a]).average_rider()
            tid = recover_with_speed(d, d.k_tid.values.astype(str), minutes, base, ride, starts=starts, shuffles=shuffles, verbose=False)
            d = add_tracked_riders(d, tid)
        np.save(f, tid)
    return add_tracked_riders(d, np.load(f))


def all_splits(d, m, a, y, f):
    """Ten rider splits that are nearly as likely as each other. The equation is averaged over all of them, because for some
    orders it stays unclear which rider took them. Returns two versions, see `other_splits`."""
    own = d.k_tid.values.astype(str)
    if SPLIT_BY_INPUTS_ONLY:                # the same for every fold: no delivery time is involved
        f = os.path.join(os.path.dirname(f), "inputs_others.npy")
    if not os.path.exists(f):
        minutes = np.full(len(d), np.nan)
        if SPLIT_BY_INPUTS_ONLY:
            ride = base = np.ones(len(d))
            np.save(f, np.array(other_splits(d, own, minutes, base, ride)[0]))
        else:
            minutes[a] = y[a]
            ride, base = City(d, m).fit(a, y[a]).average_rider()
            np.save(f, np.array(other_splits(d, own, minutes, base, ride, members=10, past_only=PAST_ONLY)))
    if SPLIT_BY_INPUTS_ONLY:
        t = [own, *np.load(f)]
        return t, t
    return np.load(f)


def equation(d, m, hidden, seen, a, y, rows, past=False):
    if past:                            # lasting traits from the whole training set, today's position from the past only
        c = City(add_tracked_riders(d, seen), m).fit(a, y)
        return c.with_riders(add_tracked_riders(d, hidden)).predict().iloc[rows].reset_index(drop=True)
    tid = seen.copy()
    tid[rows] = hidden[rows]            # an order's own delivery time must not choose its rider while it is predicted
    return City(add_tracked_riders(d, tid), m).fit(a, y).predict().iloc[rows].reset_index(drop=True)


def average(E):
    """Mean over the rider splits, plus the best split's own prediction and how much the splits disagree."""
    out = sum(E) / len(E)
    out["eq_main"], out["eq_spread"] = E[0]["eq"], np.std([e["eq"].values for e in E], axis=0)
    return out


def fold_data(d, m, a, q, y, f):
    """Feature tables for training rows a and query rows q; the equation's columns are out-of-fold inside a."""
    if os.path.exists(f):
        return pd.read_pickle(f)
    inner = list(KFold(5, shuffle=True, random_state=3).split(a))
    d = split_riders(d, m, a, y, f.replace(".pkl", "_riders.npy"))
    splits = list(zip(*all_splits(d, m, a, y, f.replace(".pkl", "_others.npy"))))
    r = Parallel(4)(delayed(equation)(d, m, h, s, *w, PAST_ONLY) for h, s in splits for w in [(a[u], y[a[u]], a[v]) for u, v in inner] + [(a, y[a], q)])
    r = [average(r[j::6]) for j in range(6)]
    if PAST_ONLY:
        d = add_tracked_riders(d, splits[0][0])
    Ea = pd.concat([e.set_index(v) for e, (_, v) in zip(r[:5], inner)]).sort_index()
    hist = d.iloc[a].copy()
    hist["resid"] = residuals(hist, fit_residual(hist))
    route = pd.DataFrame({"r_" + c: np.asarray(v) for c, v in City(d, m).route.items()})
    out = []
    for rows, own, E in ((a, True, Ea), (q, False, r[5])):
        X = features_v7(d.iloc[rows], hist, own, ids=True).reset_index(drop=True).drop(columns=DATE_COLS, errors="ignore")
        out.append(pd.concat([X, route.iloc[rows].reset_index(drop=True), E.reset_index(drop=True)], axis=1))
    pd.to_pickle(out, f)
    return out


def trust(X, y):
    """How much each training order counts: long orders vary more, and so do the orders of erratic riders. Weighing them
    less keeps the average right and lets the trees see small effects."""
    var = 1.6 ** 2 + (.088 * X["eq"].values) ** 2
    z = pd.DataFrame({"k": X["rider_id"].astype(str).values, "z": (y - X["eq"].values) ** 2 / var})
    g = z.groupby("k")["z"].agg(["sum", "count"])
    w = 1 / (var * z.k.map((g["sum"] + 20) / (g["count"] + 20)).clip(lower=.8).values)
    return w / w.mean()


def fit_predict(fam, target, seed, size, Xa, ya, Xb, yb=None, n=None, threads=4):
    ea, eb = Xa["eq"].values, Xb["eq"].values
    sa, sb = (np.ones(len(ea)), np.ones(len(eb))) if target == "res" else (ea, eb)      # the target is (y - equation) / scale
    za, wa = (ya - ea) / sa, trust(Xa, ya) * sa ** 2 / np.mean(sa ** 2)
    zb = None if yb is None else (yb - eb) / sb
    dec = lambda z: eb + z * sb
    cats = [c for c in Xa if not pd.api.types.is_numeric_dtype(Xa[c])]
    A, B = Xa.copy(), Xb.copy()
    if fam == "cat":
        for c in cats:
            A[c], B[c] = A[c].astype(str), B[c].astype(str)
        p = dict(iterations=n or 8000, learning_rate=.06, depth=size, l2_leaf_reg=10, random_seed=seed, verbose=0,
                 thread_count=threads, allow_writing_files=False)
        if n:
            return dec(cb.CatBoostRegressor(**p).fit(A, za, cat_features=cats, sample_weight=wa).predict(B)), n
        m = cb.CatBoostRegressor(**p, od_type="Iter", od_wait=250).fit(
            cb.Pool(A, za, cat_features=cats, weight=wa), eval_set=cb.Pool(B, zb, cat_features=cats, weight=sb ** 2))
        return dec(m.predict(B)), m.get_best_iteration() + 1
    for c in cats:
        if c in ("rest_id", "drop_id"):          # too many levels for LightGBM; the equation already carries them
            A, B = A.drop(columns=c), B.drop(columns=c)
        else:
            u = sorted(A[c].astype(str).unique())
            A[c], B[c] = pd.Categorical(A[c].astype(str), u), pd.Categorical(B[c].astype(str), u)
    p = dict(n_estimators=n or 8000, learning_rate=.03, num_leaves=size, min_child_samples=100, subsample=.8, subsample_freq=1,
             colsample_bytree=.3, cat_smooth=50, reg_lambda=10, random_state=seed, verbose=-1, n_jobs=threads, deterministic=True)
    if n:
        return dec(lgb.LGBMRegressor(**p).fit(A, za, sample_weight=wa).predict(B)), n
    m = lgb.LGBMRegressor(**p).fit(A, za, sample_weight=wa, eval_set=[(B, zb)], eval_sample_weight=[sb ** 2],
                                   callbacks=[lgb.early_stopping(250, verbose=False)])
    return dec(m.predict(B)), m.best_iteration_


def main(data, out, only=None, new_map=False):
    os.makedirs(out, exist_ok=True)
    P = lambda f: os.path.join(out, f)
    d, ntr = load(data, out)
    y = d.delivery_minutes.values[:ntr]
    everyone = np.arange(ntr)
    if not os.path.exists(P("river_map.json")) and os.path.exists(SAVED_MAP) and not new_map:
        shutil.copy(SAVED_MAP, P("river_map.json"))
    if not os.path.exists(P("river_map.json")):
        json.dump(find_river(d, everyone, y), open(P("river_map.json"), "w"))
    m = json.load(open(P("river_map.json")))
    folds = list(KFold(5, shuffle=True, random_state=42).split(everyone))
    eq = np.zeros(ntr)
    for f, (a, b) in enumerate(folds):
        eq[b] = fold_data(d, m, a, b, y, P(f"fold{f}.pkl"))[1]["eq"].values
    print(f"city equation alone: CV RMSE {rmse(eq, y):.4f}", flush=True)
    Xa, Xt = fold_data(d, m, everyone, np.arange(ntr, len(d)), y, P("full.pkl"))
    for name in only or MODELS:
        if os.path.exists(P(f"city_{name}.npz")):
            continue
        t0, spec, oof, its = time.time(), MODELS[name], np.zeros(ntr), []
        for f, (a, b) in enumerate(folds):
            A, B = pd.read_pickle(P(f"fold{f}.pkl"))
            oof[b], it = fit_predict(*spec, A, y[a], B, y[b])
            its.append(it)
            print(f"  {name} fold {f}: rmse {rmse(oof[b], y[b]):.4f}, iters {it}", flush=True)
        n = int(np.mean(its) * 1.1)
        test, _ = fit_predict(*spec, Xa, y, Xt, n=n)
        np.savez(P(f"city_{name}.npz"), oof=oof, test=test)
        print(f"{name}: CV RMSE {rmse(oof, y):.4f}, final iters {n}, {time.time() - t0:.0f}s", flush=True)
    if only:
        return
    z = {k: np.load(P(f"city_{k}.npz")) for k in MODELS}
    O = np.column_stack([eq] + [z[k]["oof"] for k in MODELS])
    T = np.column_stack([Xt["eq"].values] + [z[k]["test"] for k in MODELS])
    w, _ = nnls(O, y)
    cv = rmse(O @ w, y)
    sub = pd.DataFrame({"id": d.id.values[ntr:], "delivery_minutes": np.round(np.clip(T @ w, y.min(), y.max()), 3)})
    sub.to_csv(P("submission.csv"), index=False)
    json.dump(dict(weights=dict(zip(["equation", *MODELS], map(float, w))), cv_rmse=cv, equation_cv=rmse(eq, y)), open(P("blend_city.json"), "w"), indent=1)
    print("weights", dict(zip(["equation", *MODELS], w.round(3))), f"CV RMSE {cv:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--new-map", action="store_true", help="learn the river map again instead of using src/river_map_reference.json")
    ap.add_argument("--riders", choices=["speed", "inputs", "past"], default="speed")
    args = vars(ap.parse_args())
    riders = args.pop("riders")
    SPLIT_BY_INPUTS_ONLY, PAST_ONLY = riders == "inputs", riders == "past"
    main(**args)
