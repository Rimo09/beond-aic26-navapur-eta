"""The city equation: how a Navapur delivery time is built.

    minutes = ride(path, rider, vehicle, hour) * slow-day factor
            + reach(distance from the rider's last drop)
            + kitchen(restaurant, extra items, dinner rush, festival evening)
            + handover(partner, building)

`path` is the straight line, or the way over the nearest of three bridges when the trip crosses the river.

What each part is allowed to see (organisers' ruling of 22 Dec 2026):
* River, bridges, buildings, kitchens and rider habits are static characteristics, learned from the training orders.
* Whether today is a slow day, or a festival evening, is a time-dependent state. When an order is predicted, it is
  inferred only from orders delivered (slow day) or placed (festival) before that order.
"""
import json
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.optimize import minimize
from joblib import Parallel, delayed
from navapur_features import geometry, WORK_COLS

CENTRE_X, CENTRE_Y = 7984.495, 1833.894          # km, median restaurant position
RIDGE = dict(rider=8, rider_hour=30, rider_dist=120, veh_dist=50, day=15, day_veh=40, day2=400,
             slow_veh=100, slow_hour=60, slow_rider=100, building=.12, rest=.11, rest_hour=4., rest_rush=.08, rest_items=1.)
SD0, SD1 = 2., .085                              # noise: sqrt(2^2 + (8.5% of the prediction)^2)
SLOW_PRIOR, FEST_PRIOR, FEST_VOLUME = .17, .05, 2.4


def _xy(d):
    A = np.c_[d.restaurant_lon * 106.4 - CENTRE_X, d.restaurant_lat * 111 - CENTRE_Y]
    B = np.c_[d.drop_lon * 106.4 - CENTRE_X, d.drop_lat * 111 - CENTRE_Y]
    return A, B


def river_route(A, B, m):
    """m: dict(y, x, bridges). Returns path km, crossing flag, bridge index, signed distance of each end from the river."""
    ny, nx, br = np.asarray(m["y"]), np.asarray(m["x"]), np.asarray(m["bridges"])
    u, v = A[:, 0] - np.interp(A[:, 1], ny, nx), B[:, 0] - np.interp(B[:, 1], ny, nx)
    cross = u * v < 0
    P = np.stack([np.hypot(*(A - q).T) + np.hypot(*(B - q).T) for q in br], 1)
    L = np.hypot(*(A - B).T)
    path = np.where(cross, P.min(1), L)
    return dict(path=path, cross=cross.astype(float), detour=path - L,
                bridge=np.where(cross, P.argmin(1), -1).astype(float), side_a=u, side_b=v)


def _onehot(k):
    c, u = pd.factorize(np.asarray(k).astype(str))
    return sp.csr_matrix((np.ones(len(c)), (np.arange(len(c)), c)), shape=(len(c), len(u)))


def _times(M, v):
    return sp.diags(np.asarray(v, float)) @ M


def _col(v):
    return sp.csr_matrix(np.asarray(v, float).reshape(-1, 1))


def _z(v):
    v = np.nan_to_num(np.asarray(v, float))
    return _col((v - v.mean()) / (v.std() + 1e-9))


class City:
    """Design blocks for all orders (train then test). `y` arguments are always training minutes only."""

    def __init__(s, d, city_map=None):
        s.d, s.n = d, len(d)
        s.A, s.B = _xy(d)
        s.straight = np.hypot(*(s.A - s.B).T)
        s.h = (d.t.dt.hour + d.t.dt.minute / 60).values
        s.day, s.tmin, s.rider = d.k_date.values.astype(str), d.tmin.values, d.k_tid.values.astype(str)
        kd = d.k_drop.astype(str).values.astype(object)
        size = pd.Series(kd).map(pd.Series(kd).value_counts()).values
        s.building = np.where((kd == "-1") | (size < 2), "single", kd).astype(str)
        hour, dow = s.h.astype(int), d.t.dt.dayofweek.values
        we = (dow >= 5) * 100 + hour
        s.o = dict(veh=_onehot(d.veh), rider=_onehot(s.rider), rest=_onehot(d.k_rclc), hour=_onehot(hour), we=_onehot(we),
                   veh_hour=_onehot(d.veh.astype(str).values + hour.astype(str).astype(object)), day=_onehot(s.day),
                   day_veh=_onehot(d.day_veh if "day_veh" in d else (pd.Series(s.day) + d.veh.astype(str).values)),
                   building=_onehot(s.building), partner=_onehot(d.partner), items=_onehot(d.items_count),
                   cuisine=_onehot(d.cuisine), dow=_onehot(dow))
        s.days = pd.factorize(s.day)[1]
        s.harm = [f(2 * np.pi * j * s.h / 24) for j in (1, 2, 3, 4) for f in (np.sin, np.cos)]
        g = geometry(d)
        s.geo = [_z(g[c]) for c in g.columns]
        s.work = [_z(np.log1p(np.nan_to_num(d[c].values.astype(float), nan=0).clip(0))) for c in WORK_COLS]
        hop = np.nan_to_num(d.hop1.values.astype(float), nan=5.).clip(.05, 20)
        ago = pd.cut(np.nan_to_num(d.ago1.values.astype(float), nan=1e6), [-1, 10, 20, 30, 40, 50, 60, 80, 120, 240, 1e9], labels=False)
        s.reach = sp.hstack([_col(np.ones(s.n)), _col(np.log(hop)), _onehot(ago)]).tocsr()
        s.reach_lam = np.r_[1e-3, 4, np.full(s.reach.shape[1] - 2, 4.)]
        s.use_buildings = True
        s._festival()
        s.set_map(city_map)

    def set_map(s, m):
        s.map = m
        s.route = river_route(s.A, s.B, m) if m else dict(path=s.straight, cross=np.zeros(s.n))

    def _festival(s):
        """Festival evenings have about 2.5x the usual orders between 17:00 and 22:00."""
        mod = s.tmin % 1440
        ev = (mod >= 1020) & (mod < 1320)
        ct = pd.Series(ev).groupby(s.day).sum()
        s.fest_days = list(ct.index[ct > 1.8 * ct.median()])
        s.fest = (np.isin(s.day, s.fest_days) & ev).astype(float)          # used to fit coefficients
        grid = np.arange(0, 301, 5)
        normal = ~np.isin(s.day, s.fest_days) & ev
        usual = np.r_[0, np.cumsum(np.histogram(mod[normal] - 1020, bins=grid)[0] / (len(ct) - len(s.fest_days)))]
        lo = np.zeros(s.n)
        for _, i in pd.Series(np.arange(s.n)).groupby(s.day).indices.items():      # used to predict: only orders placed before
            seen = np.searchsorted(np.sort(mod[i][ev[i]]), mod[i], side="left")
            lo[i] = seen * np.log(FEST_VOLUME) - (FEST_VOLUME - 1) * np.interp(np.clip(mod[i] - 1020, 0, 300), grid, usual)
        lo += np.log(FEST_PRIOR / (1 - FEST_PRIOR))
        s.p_fest = ev / (1 + np.exp(-np.clip(lo, -30, 30)))

    def _curve(s, M):
        return sp.hstack([_times(M, b) for b in s.harm])

    def ride_block(s, slow, fest):
        o, R = s.o, RIDGE
        L = np.log(np.maximum(s.route["path"], .15))
        c = L - L.mean()
        b = [(_col(np.ones(s.n)), 1e-3), (_col(L), 1e-3), (_col(fest), 10), (o["veh"], 5), (_times(o["veh"], c), R["veh_dist"]),
             (o["rider"], R["rider"]), (s._curve(o["rider"]), R["rider_hour"]), (_times(o["rider"], c), R["rider_dist"]),
             (o["hour"], 5), (o["we"], 20), (o["veh_hour"], 40), (_col(s.route["cross"]), 50)] + [(q, 50) for q in s.geo]
        if slow is None:        # first pass: one free level per day, only to find out which days are slow
            return b + [(o["day"], R["day"]), (o["day_veh"], R["day_veh"])]
        return b + [(_col(slow), .1), (_times(o["veh"], slow), R["slow_veh"]), (_times(o["hour"], slow), R["slow_hour"]),
                    (_times(o["rider"], slow), R["slow_rider"]), (o["day"], R["day2"])]

    def add_block(s, slow, fest, kitchen):
        o, R = s.o, RIDGE
        rush = (s.h >= 18) & (s.h < 22)
        return [(_col(np.ones(s.n)), 1e-3), (_col(slow), .1), (o["partner"], .05), (o["rest"], R["rest"]),
                (s._curve(o["rest"]), R["rest_hour"]), (_times(o["rest"], rush), R["rest_rush"]),
                (_times(o["rest"], s.d.items_count.values - 2.), R["rest_items"]), (o["hour"], .05), (o["we"], .2),
                (o["items"], .2), (o["cuisine"], .2), (o["dow"], .5)] + [(w, .5) for w in s.work] + \
               [(o["building"], R["building"] if s.use_buildings else 1e6), (_col(fest), .1), (_col(fest * kitchen), .1)]

    def design(s, slow, fest, kitchen):
        ride, add = s.ride_block(slow, fest), s.add_block(np.zeros(s.n) if slow is None else slow, fest, kitchen)
        X = [sp.hstack([b for b, _ in q]).tocsr() for q in (ride, add)]
        lam = [np.concatenate([np.full(b.shape[1], float(l)) for b, l in q]) for q in (ride, add)]
        return [X[0], s.reach, X[1]], np.concatenate([lam[0], s.reach_lam, lam[1]])

    @staticmethod
    def parts(X, t):
        c = np.cumsum([0] + [x.shape[1] for x in X])
        return [np.exp(np.clip(X[0] @ t[:c[1]], -8, 6)), np.exp(np.clip(X[1] @ t[c[1]:c[2]], -8, 6)), X[2] @ t[c[2]:]]

    def _fit(s, X, lam, a, ya, iters):
        """Ridge + pseudo-Huber loss in noise units. L-BFGS on rescaled parameters; no randomness."""
        Xa = [x[a] for x in X]
        XT = [x.T.tocsr() for x in Xa]
        sq = [x.multiply(x).T.tocsr() for x in Xa]
        c = np.cumsum([0] + [x.shape[1] for x in X])
        t = np.zeros(c[-1])
        t[0], t[1], t[c[1]], t[c[2]] = np.log(4.), .8, np.log(1.5), 15.
        for it in (150, iters):
            P = s.parts(Xa, t)
            W = np.sqrt(SD0 ** 2 + (SD1 * np.maximum(sum(P), 5.)) ** 2)
            sc = 1 / np.sqrt(np.concatenate([sq[0] @ (P[0] / W) ** 2, sq[1] @ (P[1] / W) ** 2, sq[2] @ (1 / W ** 2)]) + lam)

            def f(u):
                t = u * sc
                P = s.parts(Xa, t)
                e = (sum(P) - ya) / W / 2.5
                q = np.sqrt(1 + e * e)
                dS = 2.5 * e / q / W
                g = np.concatenate([XT[0] @ (dS * P[0]), XT[1] @ (dS * P[1]), XT[2] @ dS]) + lam * t
                return 6.25 * (q - 1).sum() + .5 * (lam * t * t).sum(), g * sc
            t = minimize(f, t / sc, jac=True, method="L-BFGS-B", options=dict(maxiter=it, maxcor=20, ftol=1e-7)).x * sc
        return t

    def fit(s, a, y, quick=False):
        """a: row numbers of the training orders to learn from, y: their minutes."""
        z = np.zeros(s.n)
        X, lam = s.design(None, z, z)
        t = s._fit(X, lam, a, y, 250)
        nd, nv = s.o["day"].shape[1], s.o["day_veh"].shape[1]
        lev = pd.Series(t[X[0].shape[1] - nv - nd:X[0].shape[1] - nv], s.days)
        s.slow_days = sorted(lev.index[lev > .2])
        s.kitchen = s.parts(X, t)[2] / 10 - 2
        if quick:
            s.fitted = s.parts(X, t)
            return s
        s.slow = np.isin(s.day, s.slow_days).astype(float)
        X, lam = s.design(s.slow, s.fest, s.kitchen)
        s.t, s.a, s.y = s._fit(X, lam, a, y, 700), a, np.asarray(y, float)
        s.nride = X[0].shape[1]
        return s

    def predict(s):
        """Every order, with today's state inferred from the past only. Returns a feature table."""
        t = s.t.copy()
        t[s.nride - s.o["day"].shape[1]:s.nride] = 0            # no per-day level may leak into a prediction
        P0, P1 = [s.parts(s.design(np.full(s.n, r), s.p_fest, s.kitchen)[0], t) for r in (0., 1.)]
        S0, S1 = np.maximum(sum(P0), 1.), np.maximum(sum(P1), 1.)
        a, y, was = s.a, s.y, s.slow[s.a] > 0
        S, ride = np.where(was, S1[a], S0[a]), np.where(was, P1[0][a], P0[0][a])
        # the loss is robust, so riders with many very slow orders are pulled to their typical ride; bring them to their mean
        w = 1 / (SD0 ** 2 + (SD1 * S) ** 2)
        q = pd.DataFrame({"k": s.rider[a], "n": w * ride * (y - S), "d": w * ride ** 2}).groupby("k").sum()
        adj = pd.Series(s.rider).map(q.n / (q.d + 30)).fillna(0).values
        # evidence for a slow day, order by order
        sd = lambda v: 1.15 * np.sqrt(SD0 ** 2 + (SD1 * v) ** 2)
        ll = lambda v: -np.log(sd(v)) - 3 * np.log1p(((y - v) / sd(v)) ** 2 / 5)
        share = P0[0] / S0
        res = np.clip(np.log(y / S), -.4, .4)
        g_all = pd.DataFrame({"day": s.day[a], "end": s.tmin[a] + y, "lr": np.clip(ll(S1[a]) - ll(S0[a]), -4, 4),
                              "num": share[a] * res, "den": share[a] ** 2}).sort_values("end", kind="mergesort")
        lo, drift, seen = np.full(s.n, np.log(SLOW_PRIOR / (1 - SLOW_PRIOR))), np.zeros(s.n), np.zeros(s.n)
        rows = pd.Series(np.arange(s.n)).groupby(s.day).indices
        for k, g in g_all.groupby("day"):
            i = rows[k]
            j = np.searchsorted(g.end.values, s.tmin[i], side="left")      # delivered before this order was placed
            cum = lambda c: np.r_[0, g[c].cumsum().values][j]
            lo[i] += cum("lr")
            drift[i] = cum("num") / (cum("den") + .13 ** 2 / .04 ** 2)
            seen[i] = j
        p = 1 / (1 + np.exp(-np.clip(lo, -30, 30)))
        ride = ((1 - p) * P0[0] + p * P1[0]) * (1 + adj) * np.exp(drift)
        add = (1 - p) * P0[2] + p * P1[2]
        return pd.DataFrame({"eq": ride + add + P0[1], "eq_ride": ride, "eq_add": add, "eq_reach": P0[1], "eq_slow": p,
                             "eq_drift": drift, "eq_seen": np.log1p(seen), "eq_adj": adj, "eq_fest": s.p_fest})


def _refine(city, a, y, ny, x0, br0, steps, smooth, seed=0):
    """Move river nodes (alone, or 2 to 3 neighbours together) and bridges while the equation's leftover error falls."""
    ride, reach, add = city.fitted
    A, B, L = city.A[a], city.B[a], city.straight[a]
    c = ride[a] / np.maximum(city.route["path"][a], .15) ** .9
    base = (reach + add)[a]
    sd = 2 * np.sqrt(SD0 ** 2 + (SD1 * np.maximum(base + ride[a], 5.)) ** 2)
    n, rng = len(ny), np.random.default_rng(seed)

    def loss(q):
        r = river_route(A, B, dict(y=ny, x=q[:n], bridges=q[n:].reshape(-1, 2)))["path"]
        e = (base + c * np.maximum(r, .15) ** .9 - y) / sd
        return (4 * (np.sqrt(1 + e * e) - 1)).sum() + smooth * np.square(np.diff(q[:n], 2)).sum()
    q = np.r_[x0, np.asarray(br0).ravel()]
    cur = loss(q)
    for k in range(n, len(q), 2):           # look around each bridge first: 2.5 km either way
        for dx in np.arange(-2.5, 2.6, .5):
            for dy in np.arange(-2.5, 2.6, .5):
                z = q.copy()
                z[k:k + 2] = np.r_[x0, np.asarray(br0).ravel()][k:k + 2] + (dx, dy)
                v = loss(z)
                if v < cur - .5:
                    q, cur = z, v
    moves = [np.eye(len(q))[j] for j in range(len(q))]
    moves += [np.r_[[1. if j <= i < j + w else 0. for i in range(n)], np.zeros(len(q) - n)] for w in (2, 3) for j in range(n - w + 1)]
    for lo, hi in [(-99, v) for v in (-9, -8, -7, -6, -5)] + [(v, 99) for v in (5, 6, 7, 8, 9)]:      # a whole end of the river, with its bridge
        node = ((ny > lo) & (ny < hi)).astype(float)
        inside = [float(lo < v < hi) for v in q[n + 1::2]]
        moves += [np.r_[node, np.ravel([[v, 0.] for v in inside])], np.r_[node, np.zeros(len(q) - n)]]
    for st in steps:
        for _ in range(8):
            gain = 0
            for j in rng.permutation(len(moves)):
                for s in (-st, st):
                    while True:
                        z = q + s * moves[j]
                        v = loss(z)
                        if v >= cur - .5:
                            break
                        gain, q, cur = gain + cur - v, z, v
            if gain < 20:
                break
    return q[:n], q[n:].reshape(-1, 2), cur


def find_river(d, a, y, verbose=True, starts_n=12, workers=4):
    """Learn the river and its bridges from training delivery times alone. Trips over the river run late in a way that
    distance cannot explain. Start: the straight line that best separates late trips, bridges at three rough heights."""
    c = City(d)
    c.use_buildings = False         # otherwise buildings on the far bank soak up the river's delay before it is found
    c.fit(a, y, quick=True)
    e = np.clip(np.log(y / np.maximum(sum(c.fitted)[a], 1.)), -.5, .5)
    best = None
    for x0 in np.arange(-3, 3.1, .5):
        for sl in np.arange(-.8, .81, .1):
            k = river_route(c.A[a], c.B[a], dict(y=[-20, 20], x=[x0 - 20 * sl, x0 + 20 * sl], bridges=[[0, 0]]))["cross"] > 0
            if k.sum() > 3000:
                v = (e[k].mean() - e[~k].mean()) * np.sqrt(k.mean() * (1 - k.mean()))
                if best is None or v > best[0]:
                    best = (v, x0, sl)
    _, x0, sl = best
    if verbose:
        print(f"river start: x = {x0:.1f} + {sl:.1f} y", flush=True)
    # coarse shape: several random starting shapes, judged on a third of the training orders
    ny, third = np.arange(-12, 12.01, 1.5), np.arange(0, len(a), 3)
    starts = []
    for seed in range(starts_n):
        rng = np.random.default_rng(seed)
        bump = np.interp(ny, np.linspace(-12, 12, 7), rng.normal(0, 1.2, 7)) if seed else 0
        starts.append((c, a[third], y[third], ny, x0 + sl * ny + bump, [[x0 + sl * q, q] for q in (-9., 0., 9.)], (1., .4, .15), 3, seed))
    found = Parallel(workers)(delayed(_refine)(*q) for q in starts)
    x, br, v = min(found, key=lambda q: q[2])
    if verbose:
        print("coarse losses", sorted(round(q[2]) for q in found), flush=True)
    c.set_map(dict(y=ny.tolist(), x=x.tolist(), bridges=br.tolist()))
    c.fit(a, y, quick=True)
    for gap, steps, smooth, c.use_buildings in ((1.5, (1., .4, .15), 3, False), (1., (1.6, .8, .4, .2, .1), 20, False), (1., (1.6, .8, .4, .2, .1, .05), 20, True), (.5, (1.6, .8, .4, .2, .1, .05), 100, True), (.5, (.2, .1, .05, .02), 100, True), (.5, (.1, .05, .02), 100, True)):
        new = np.arange(-12, 12.01, gap)
        x, ny = np.interp(new, ny, x), new
        x, br, v = _refine(c, a, y, ny, x, br, steps, smooth)
        c.set_map(dict(y=ny.tolist(), x=x.round(3).tolist(), bridges=br.round(3).tolist()))
        c.fit(a, y, quick=True)
        if verbose:
            print(f"  nodes every {gap} km: loss {v:.0f}, bridges {br.round(2).tolist()}", flush=True)
    return polish(c, a, y, verbose, workers=workers)


def polish(c, a, y, verbose=True, rounds=3, tries=12, workers=4):
    """The two ends of the river carry few trips, so the search can settle in a wrong bend there. Nudge either end at
    random (fixed seeds), search again, and keep a nudge only if the training error falls."""
    for r in range(rounds):
        ny, br, third = np.arange(-12, 12.01, 1.), np.array(c.map["bridges"]), np.arange(r % 3, len(a), 3)
        x, jobs = np.interp(ny, c.map["y"], c.map["x"]), []
        for k in range(tries):
            rng = np.random.default_rng(1000 * r + k)
            nx, nb = x.copy(), br.copy()
            if k:
                far = (lambda v: np.clip(v - 4, 0, None)) if k % 2 else (lambda v: np.clip(-v - 4, 0, None))
                push, bend = rng.normal(0, .5), rng.normal(0, .06)
                nx = nx + push * np.minimum(far(ny), 3) / 1.5 + bend * far(ny) ** 2
                nb = nb + (far(nb[:, 1]) > 0)[:, None] * rng.normal(0, .5, 2)
                nb[:, 0] += push * np.minimum(far(nb[:, 1]), 3) / 1.5
            jobs.append((c, a[third], y[third], ny, nx, nb, (.4, .15, .05), 10, k))
        x, br, v = min(Parallel(workers)(delayed(_refine)(*j) for j in jobs), key=lambda q: q[2])
        c.set_map(dict(y=ny.tolist(), x=x.round(3).tolist(), bridges=br.round(3).tolist()))
        c.fit(a, y, quick=True)
        if verbose:
            print(f"  polish {r + 1}: loss {v:.0f}, bridges {br.round(2).tolist()}", flush=True)
    fine = np.arange(-12, 12.01, .5)
    x, br, v = _refine(c, a, y, fine, np.interp(fine, ny, x), br, (.1, .05, .02), 100)
    c.set_map(dict(y=fine.tolist(), x=x.round(3).tolist(), bridges=br.round(3).tolist()))
    if verbose:
        print(f"  final: loss {v:.0f}, bridges {br.round(2).tolist()}", flush=True)
    return c.map
