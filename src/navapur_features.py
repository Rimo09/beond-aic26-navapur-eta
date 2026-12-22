"""Feature engineering for the Navapur delivery-time model (AIC 2026).

Every time-dependent feature for an order uses only training orders that were
placed AND delivered before that order was placed (organisers' ruling, 21 Dec 2026).
"""
import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("2026-10-01")
PAY_MAP = {"upi": "upi", "card": "card", "wallet": "wallet", "cod": "cash",
           "cash": "cash", "cash_on_delivery": "cash"}
VEH_MAP = {"motorcycle": "motorcycle", "bike": "motorcycle", "scooty": "scooter",
           "scooter": "scooter", "electric_scooter": "ev", "ev": "ev",
           "e-scooter": "ev", "bicycle": "bicycle", "cycle": "bicycle"}
CATS = {
    "partner": ["A", "B", "C"],
    "pay": ["card", "cash", "upi", "wallet"],
    "veh": ["bicycle", "ev", "motorcycle", "scooter"],
    "cuisine": ["Biryani", "Cafe", "Chinese", "Desserts", "Fast Food",
                "North Indian", "Pizza", "South Indian"],
}


def clean(df):
    """Detect the partner system, parse time to IST, normalise labels, add distance."""
    df = df.copy()
    s = df["order_time"].astype(str).str.strip()
    df["partner"] = np.where(s.str.endswith("Z"), "C", np.where(s.str[2] == "-", "B", "A"))
    t = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    m = df.partner == "A"; t[m] = pd.to_datetime(s[m], format="%Y-%m-%d %H:%M:%S")
    m = df.partner == "B"; t[m] = pd.to_datetime(s[m], format="%d-%m-%Y %H:%M")
    m = df.partner == "C"  # partner C logs UTC -> convert to IST
    t[m] = pd.to_datetime(s[m], format="%Y-%m-%dT%H:%M:%SZ") + pd.Timedelta(hours=5, minutes=30)
    df["t"] = t
    la1, lo1, la2, lo2 = [np.radians(df[c]) for c in
                          ["restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon"]]
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    df["dist_km"] = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    df["pay"] = df.payment_method.astype(str).str.lower().map(PAY_MAP)
    df["veh"] = df.rider_vehicle.astype(str).str.lower().map(VEH_MAP)
    bad = df.pay.isna() | df.veh.isna() | df.t.isna()
    if bad.any():
        raise ValueError(f"Unrecognised payment, vehicle or time format in rows: {list(df.index[bad][:10])}")
    df["tmin"] = (df.t - EPOCH).dt.total_seconds() / 60
    df["k_rider"] = (df.partner + "_" + df.veh + "_" + df.rider_age.astype(float).fillna(-1).astype(str)
                     + "_" + df.rider_rating.astype(float).astype(str))
    df["k_rest3"] = df.restaurant_lat.round(3).astype(str) + "_" + df.restaurant_lon.round(3).astype(str)
    df["k_date"] = df.t.dt.strftime("%Y-%m-%d")
    return df


def base_features(df):
    X = pd.DataFrame(index=df.index)
    for c in ["restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon", "restaurant_rating",
              "items_count", "order_value", "rider_age", "rider_rating", "dist_km"]:
        X[c] = df[c].astype(float)
    X["dlat"] = df.drop_lat - df.restaurant_lat
    X["dlon"] = df.drop_lon - df.restaurant_lon
    X["manh"] = X.dlat.abs() * 111 + X.dlon.abs() * 106.6
    X["bearing"] = np.degrees(np.arctan2(X.dlon, X.dlat))
    t = df.t
    X["hour"] = t.dt.hour + t.dt.minute / 60
    X["dow"] = t.dt.dayofweek
    X["doy"] = (t - EPOCH).dt.days
    X["dom"] = t.dt.day
    for c in ["partner", "pay", "veh", "cuisine"]:
        X[c] = pd.Categorical(df[c], categories=CATS[c])
    X["age_na"] = df.rider_age.isna().astype(int)
    X["val_per_item"] = df.order_value / df.items_count
    for ang in [15, 30, 45, 60]:
        r = np.radians(ang)
        for pre in ["restaurant", "drop"]:
            X[f"{pre}_rot{ang}"] = X[pre + "_lat"] * np.cos(r) + X[pre + "_lon"] * np.sin(r)
    return X


def fit_residual(train):
    """Per-partner straight-line fit of minutes on distance; returns coefficients."""
    return {p: np.polyfit(g.dist_km, g.delivery_minutes, 1) for p, g in train.groupby("partner")}


def residuals(train, coefs):
    r = train.delivery_minutes.astype(float).copy()
    for p, co in coefs.items():
        m = train.partner == p
        r[m] = train.delivery_minutes[m] - np.polyval(co, train.dist_km[m])
    return r.values


def past_encoding(src_key, src_done, src_r, q_key, q_t, smooth=10):
    """Smoothed mean of residuals over source orders with the same key that were
    delivered strictly before the query order was placed. Returns (mean, count)."""
    S = pd.DataFrame({"k": src_key, "t": src_done, "r": src_r, "q": 0, "i": -1})
    Q = pd.DataFrame({"k": q_key, "t": q_t, "r": 0.0, "q": 1, "i": np.arange(len(q_key))})
    A = pd.concat([S, Q], ignore_index=True).sort_values(
        ["k", "t", "q"], ascending=[True, True, False], kind="mergesort")
    A["cs"] = A.r * (1 - A.q)
    A["cn"] = 1 - A.q
    g = A.groupby("k", sort=False)
    A["cs"] = g.cs.cumsum()
    A["cn"] = g.cn.cumsum()
    Qa = A[A.q == 1].sort_values("i")
    return Qa.cs.values / (Qa.cn.values + smooth), Qa.cn.values


def add_past(Xq, q, hist, names):
    """hist: cleaned training orders with columns k_*, tmin, delivery_minutes, resid."""
    Xq = Xq.copy()
    done = hist.tmin.values + hist.delivery_minutes.values
    for k in names:
        e, n = past_encoding(hist["k_" + k].values, done, hist.resid.values,
                             q["k_" + k].values, q.tmin.values)
        Xq["pe_" + k] = e
        Xq["pn_" + k] = n
    return Xq


CAT_PAST = ["rider", "date"]
LGB_PAST = ["rider", "rest3", "date"]


def features_cat(q, hist):
    X = base_features(q)
    X["rider_id"] = q.k_rider.values
    X["rest_id"] = q.k_rest3.values
    X = add_past(X, q, hist, CAT_PAST)
    for c in ["partner", "pay", "veh", "cuisine", "rider_id", "rest_id"]:
        X[c] = X[c].astype(str)
    return X


def features_lgb(q, hist):
    return add_past(base_features(q), q, hist, LGB_PAST)


# ---------------------------------------------------------------------------
# Version 3 features (21 Dec): true restaurants and rider workload.
# Both are computed on train + test inputs together. Neither uses any label.
# Workload counts only orders placed before the order itself.
# ---------------------------------------------------------------------------
WORK_COLS = ["rid_gap", "rid_gap2", "rid_n15", "rid_n30", "rid_n60", "rst_n15", "rst_n30", "rst_n60"]


def add_true_restaurants(allrows, eps=0.0003):
    """Restaurant coordinates are jittered by about 9 m around each real restaurant.
    DBSCAN recovers about 408 restaurants; the id is cluster + cuisine."""
    from sklearn.cluster import DBSCAN
    P = np.c_[allrows.restaurant_lat.values, allrows.restaurant_lon.values * np.cos(np.radians(16.5))]
    lab = DBSCAN(eps=eps, min_samples=3).fit_predict(P)
    allrows = allrows.copy()
    allrows["k_rclc"] = pd.Series(lab, index=allrows.index).astype(str) + "_" + allrows.cuisine
    return allrows


def _prev_counts(key, tmin, prefix, windows, gaps):
    d = pd.DataFrame({"k": key, "t": tmin, "i": np.arange(len(tmin))}).sort_values(["k", "t"], kind="mergesort")
    g = d.groupby("k").t
    out = pd.DataFrame(index=d.i.values)
    if gaps:
        out[prefix + "_gap"] = (d.t - g.shift(1)).values
        out[prefix + "_gap2"] = (d.t - g.shift(2)).values
    for w in windows:
        cnt = np.zeros(len(d))
        for _, idx in d.groupby("k").indices.items():
            ts = d.t.values[idx]
            cnt[idx] = np.arange(len(ts)) - np.searchsorted(ts, ts - w, side="left")
        out[f"{prefix}_n{w}"] = cnt
    return out.sort_index()


def add_workload(allrows):
    """Rider workload (gap to the same rider's previous orders, orders in the last 15/30/60 min)
    and restaurant queue (orders at the same restaurant location in the last 15/30/60 min)."""
    t = allrows.tmin.values
    r = _prev_counts(allrows.k_rider.values, t, "rid", (15, 30, 60), True)
    s = _prev_counts(allrows.k_rest3.values, t, "rst", (15, 30, 60), False)
    allrows = allrows.copy()
    for c in r.columns:
        allrows[c] = r[c].values
    for c in s.columns:
        allrows[c] = s[c].values
    return allrows


def features_cat_v3(q, hist):
    X = base_features(q)
    X["rider_id"] = q.k_rider.values
    X["rest_id"] = q.k_rclc.values
    for c in WORK_COLS:
        X[c] = q[c].values
    X = add_past(X, q, hist, CAT_PAST)
    for c in ["partner", "pay", "veh", "cuisine", "rider_id", "rest_id"]:
        X[c] = X[c].astype(str)
    return X


def features_lgb_v3(q, hist):
    X = base_features(q)
    for c in WORK_COLS:
        X[c] = q[c].values
    return add_past(X, q, hist, ["rider", "rclc", "date"])


# ---------------------------------------------------------------------------
# Version 4 features (22 Dec): route.
#  - drop_id: customer drop points clustered the same way as restaurants.
#  - geometry: where the trip lies relative to the city centre (16.52, 75.04).
#  - knn10 / knn50: mean residual minutes of the most similar past training trips
#    (nearest in restaurant + drop coordinates). For training rows these are
#    computed out-of-fold (inner 5-fold), so a row never sees its own label.
# ---------------------------------------------------------------------------
COS = np.cos(np.radians(16.5))
CENTRE = (16.52, 75.04)
GEO_COLS = ["mid_lat", "mid_lon", "r_center", "d_center", "seg_center", "core_km"]


def add_drop_clusters(allrows, eps=0.0003):
    from sklearn.cluster import DBSCAN
    P = np.c_[allrows.drop_lat.values, allrows.drop_lon.values * COS]
    lab = DBSCAN(eps=eps, min_samples=3).fit_predict(P)
    allrows = allrows.copy()
    allrows["k_drop"] = lab.astype(str)
    return allrows


def geometry(q):
    cy, px = CENTRE[0], CENTRE[1] * COS
    ay, ax = q.restaurant_lat.values, q.restaurant_lon.values * COS
    by, bx = q.drop_lat.values, q.drop_lon.values * COS
    G = pd.DataFrame(index=q.index)
    G["mid_lat"] = (ay + by) / 2
    G["mid_lon"] = (ax + bx) / 2
    G["r_center"] = np.hypot(ay - cy, ax - px) * 111
    G["d_center"] = np.hypot(by - cy, bx - px) * 111
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy + 1e-12
    s = np.clip(((px - ax) * dx + (cy - ay) * dy) / L2, 0, 1)
    G["seg_center"] = np.hypot(ax + s * dx - px, ay + s * dy - cy) * 111
    inside = sum((np.hypot(ax + u * dx - px, ay + u * dy - cy) * 111 < 3) for u in np.linspace(0, 1, 11))
    G["core_km"] = inside / 11 * q.dist_km.values
    return G


def _route(rows):
    return np.c_[rows.restaurant_lat.values, rows.restaurant_lon.values * COS,
                 rows.drop_lat.values, rows.drop_lon.values * COS]


def knn_route(src, q, k):
    """Mean residual of the k+1 nearest source trips to each query trip."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(_route(src))
    _, ix = nn.kneighbors(_route(q))
    return src.resid.values[ix].mean(axis=1)


def add_knn(X, q, hist, q_is_hist):
    from sklearn.model_selection import KFold
    X = X.copy()
    for k in (10, 50):
        if q_is_hist:      # training rows: inner out-of-fold, residuals refit on each inner part
            v = np.zeros(len(q))
            for ia, ib in KFold(5, shuffle=True, random_state=1).split(q):
                part = hist.iloc[ia].copy()
                part["resid"] = residuals(part, fit_residual(part))
                v[ib] = knn_route(part, q.iloc[ib], k)
            X[f"knn{k}"] = v
        else:
            X[f"knn{k}"] = knn_route(hist, q, k)
    return X


def features_cat_v4(q, hist, q_is_hist=False):
    X = base_features(q)
    X["rider_id"] = q.k_rider.values
    X["rest_id"] = q.k_rclc.values
    for c in WORK_COLS:
        X[c] = q[c].values
    X = pd.concat([X, geometry(q)], axis=1)
    X["drop_id"] = q.k_drop.values
    X = add_knn(add_past(X, q, hist, CAT_PAST), q, hist, q_is_hist)
    for c in ["partner", "pay", "veh", "cuisine", "rider_id", "rest_id", "drop_id"]:
        X[c] = X[c].astype(str)
    return X


def features_lgb_v4(q, hist, q_is_hist=False):
    X = base_features(q)
    for c in WORK_COLS:
        X[c] = q[c].values
    X = pd.concat([X, geometry(q)], axis=1)
    return add_knn(add_past(X, q, hist, ["rider", "rclc", "date"]), q, hist, q_is_hist)


# ---------------------------------------------------------------------------
# Version 5 (22 Dec): real riders.
# A rider's rating jitters by about +-0.06 from order to order (partner C shows it at
# 2 decimals), so partner + vehicle + age + exact rating splits one rider into several IDs.
# Within partner + vehicle + age, ratings closer than the partner's rounding step belong
# to the same rider. This finds about 98 riders instead of 300. Inputs only, no labels.
# ---------------------------------------------------------------------------
RATING_GAP = {"A": 0.15, "B": 0.6, "C": 0.045}


def add_real_riders(allrows):
    out = pd.Series(index=allrows.index, dtype=object)
    age = allrows.rider_age.fillna(-1)
    for (p, v, a), g in allrows.groupby([allrows.partner, allrows.veh, age]):
        u = np.sort(g.rider_rating.unique())
        cl = np.r_[0, np.cumsum(np.diff(u) > RATING_GAP[p])]
        m = dict(zip(u, cl))
        out[g.index] = p + "_" + v + "_" + str(a) + "_" + g.rider_rating.map(m).astype(str)
    allrows = allrows.copy()
    allrows["k_rider2"] = out.values
    return allrows


def features_cat_v5(q, hist, q_is_hist=False):
    X = base_features(q)
    X["rider_id"] = q.k_rider.values
    X["rest_id"] = q.k_rclc.values
    for c in WORK_COLS:
        X[c] = q[c].values
    X = pd.concat([X, geometry(q)], axis=1)
    X["drop_id"] = q.k_drop.values
    X["rider2_id"] = q.k_rider2.values
    X = add_knn(add_past(X, q, hist, CAT_PAST + ["rider2"]), q, hist, q_is_hist)
    for c in ["partner", "pay", "veh", "cuisine", "rider_id", "rest_id", "drop_id", "rider2_id"]:
        X[c] = X[c].astype(str)
    return X


def features_lgb_v5(q, hist, q_is_hist=False):
    X = base_features(q)
    for c in WORK_COLS:
        X[c] = q[c].values
    X = pd.concat([X, geometry(q)], axis=1)
    return add_knn(add_past(X, q, hist, ["rider", "rclc", "date", "rider2"]), q, hist, q_is_hist)


# ---------------------------------------------------------------------------
# Version 6 (22 Dec): riders recovered by movement (rider_tracker.py).
# k_tid groups orders using input columns only. Workload and position features look back only.
# ---------------------------------------------------------------------------
POS_COLS = ["hop1", "p2r1", "d2d1", "hop2", "p2r2", "d2d2", "hop_total"]


def add_tracked_riders(allrows, tid):
    allrows = allrows.copy()
    allrows["k_tid"] = tid
    t = allrows.tmin.values
    w = _prev_counts(tid, t, "rid", (15, 30, 60), True)
    for c in w.columns:
        allrows["t_" + c] = w[c].values
    A = np.c_[allrows.restaurant_lat * 111, allrows.restaurant_lon * 106.4]
    B = np.c_[allrows.drop_lat * 111, allrows.drop_lon * 106.4]
    d = pd.DataFrame({"k": tid, "t": t, "i": np.arange(len(t))}).sort_values(["k", "t"], kind="mergesort")
    g = d.groupby("k").i
    for L in (1, 2):
        d["p"] = g.shift(L)
        p = d.set_index("i").sort_index().p.values
        ok = ~np.isnan(p)
        p = np.where(ok, p, 0).astype(int)
        for name, v in (("hop", A - B[p]), ("p2r", A - A[p]), ("d2d", B - B[p])):
            allrows[f"{name}{L}"] = np.where(ok, np.hypot(*v.T), np.nan)
        allrows[f"ago{L}"] = np.where(ok, t - t[p], np.nan)
        allrows[f"pdist{L}"] = np.where(ok, allrows.dist_km.values[p], np.nan)
    allrows["hop_total"] = allrows.hop1 + allrows.dist_km
    return allrows


def add_busy(X, q, hist):
    """Rough minutes the rider still needs for the previous two orders (partner x vehicle line on distance)."""
    pv, hpv = (q.partner + q.veh).values, (hist.partner + hist.veh).values
    active = np.zeros(len(q))
    for L in (1, 2):
        left = np.full(len(q), -999.0)
        for g in np.unique(pv):
            h = hpv == g
            line = np.polyfit(hist.dist_km.values[h], hist.delivery_minutes.values[h], 1)
            m = (pv == g) & q[f"ago{L}"].notna().values
            left[m] = np.polyval(line, q[f"pdist{L}"].values[m]) - q[f"ago{L}"].values[m]
        X[f"left{L}"] = left
        active += left > 0
    X["n_active"] = active
    return X


def features_v6(q, hist, q_is_hist=False, similar_trips=True, ids=True):
    X = base_features(q)
    if ids:
        X["rider_id"], X["rest_id"] = q.k_tid.values, q.k_rclc.values
    for c in WORK_COLS:
        X[c] = q["t_" + c if c.startswith("rid") else c].values
    X = pd.concat([X, geometry(q)], axis=1)
    if ids:
        X["drop_id"] = q.k_drop.values
    for c in POS_COLS:
        X[c] = q[c].values
    X = add_past(X, q, hist, ["tid", "date", "rclc"])
    if similar_trips:
        X = add_knn(X, q, hist, q_is_hist)
    X = add_busy(X, q, hist)
    if ids:
        for c in ["partner", "pay", "veh", "cuisine", "rider_id", "rest_id", "drop_id"]:
            X[c] = X[c].astype(str)
    return X


# ---------------------------------------------------------------------------
# Version 7 (22 Dec): version 6 plus static averages over the whole training period (allowed by the
# organisers' ruling of 22 Dec: "you may use the entire training dataset ... to learn general
# characteristics"). Target: log(minutes / rough duration). Training rows get them out-of-fold.
# ---------------------------------------------------------------------------
STATIC_COLS = ["st_tid", "st_sd", "st_tid_hr", "st_rest", "st_rest_hr"]


def _static_keys(d):
    h3 = (d.t.dt.hour // 3).astype(str)
    return {"tid": d.k_tid.astype(str), "tid_hr": d.k_tid.astype(str) + "|" + h3,
            "rest": d.k_rclc.astype(str), "rest_hr": d.k_rclc.astype(str) + "|" + h3}


def static_averages(src, q, smooth=20):
    pv = (src.partner + src.veh).values
    est = np.zeros(len(src))
    for g in np.unique(pv):
        m = pv == g
        est[m] = np.polyval(np.polyfit(src.dist_km.values[m], src.delivery_minutes.values[m], 1), src.dist_km.values[m])
    v = np.log(src.delivery_minutes.values / est)
    ks, kq, out = _static_keys(src), _static_keys(q), {}
    for n in ks:
        g = pd.DataFrame({"k": ks[n].values, "v": v}).groupby("k").v.agg(["sum", "size", "std"])
        out["st_" + n] = pd.Series(kq[n].values).map(g["sum"] / (g["size"] + smooth)).fillna(0).values
        if n == "tid":
            out["st_sd"] = pd.Series(kq[n].values).map(g["std"]).values
    return pd.DataFrame(out)[STATIC_COLS]


def features_v7(q, hist, q_is_hist=False, ids=True):
    from sklearn.model_selection import KFold
    X = features_v6(q, hist, q_is_hist, True, ids)
    if q_is_hist:
        S = np.zeros((len(q), len(STATIC_COLS)))
        for ia, ib in KFold(5, shuffle=True, random_state=2).split(q):
            S[ib] = static_averages(hist.iloc[ia], q.iloc[ib]).values
    else:
        S = static_averages(hist, q).values
    for j, c in enumerate(STATIC_COLS):
        X[c] = S[:, j]
    return X
