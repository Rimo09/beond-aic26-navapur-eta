"""The city equation: how a Navapur delivery time is built.

    minutes = ride(path, rider, vehicle, hour) * slow-day factor
            + reach(distance from the rider's last drop)
            + kitchen(restaurant) * items * rush hour * festival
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
RIDGE = dict(start=0.,rider=8, rider_hour=1000, rider_dist=1e6, veh_dist=50, day=15, day_veh=40, day2=400,
             slow_veh=100, slow_hour=60, slow_bike=30, building=.12, rest=1., rest_dinner=1e6, rest_partner=60., shift=3., rider_shift=1e6, clock=10., clock_we=30.)
ROUNDS = 2
SLOW_DROP = .19, 8., 1.7      # share of slow buildings, their extra minutes, and how much these differ
BIG = 40                    # only drop points with at least this many orders are buildings; none of the small ones is slow
HOPS = (.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10)
SMOOTH = 5.                 # sharpness of 'the later of kitchen and rider'
STARTS = (7, 9, 11, 16, 18, 22)
SHIFT, SHIFT_EDGE = 5.75, .25                    # hours of a rider's shift; orders of the last minutes are only partly in it
DINNER = (19., 22.)          # dinner-only rush of some kitchens, found by moving each edge until the error stopped falling
MARKETS = ((-5.33, -2.6, 1.02), (-3.45, 1.15, 1.1), (-1.52, 5.13, .94))       # evening markets: x, y, radius in km
MARKET_HOURS = (18., 21.5), (17., 22.)          # weekdays, weekends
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


def _dummies(v, n):
    return sp.csr_matrix((np.ones(len(v)), (np.arange(len(v)), v)), shape=(len(v), n))


def _ramps(x, n):
    """Piecewise linear curve over n equal steps of a day (x in steps): each order lies between two of them."""
    lo = np.floor(x).astype(int) % n
    w = x - np.floor(x)
    r = np.arange(len(x))
    return sp.csr_matrix((np.r_[1 - w, w], (np.r_[r, r], np.r_[lo, (lo + 1) % n])), shape=(len(x), n))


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
        half = (s.h * 2).astype(int)                  # traffic and kitchens follow the clock: half-hour steps
        we = (dow >= 5) * 100 + half
        s.o = dict(veh=_onehot(d.veh), rider=_onehot(s.rider), rest=_onehot(d.k_rclc), hour=_onehot(hour), half=_onehot(half), we=_onehot(we),
                   veh_hour=_onehot(d.veh.astype(str).values + hour.astype(str).astype(object)), day=_onehot(s.day),
                   day_veh=_onehot(d.day_veh if "day_veh" in d else (pd.Series(s.day) + d.veh.astype(str).values)),
                   building=_onehot(s.building), partner=_onehot(d.partner), items=_onehot(d.items_count), pay=_onehot(d.pay),
                   cuisine=_onehot(d.cuisine), dow=_onehot(dow))
        ramp = _ramps(s.h * 2, 48)                    # traffic builds up and fades smoothly, kitchens switch at fixed times
        s.o.update(ramp=ramp, ramp_we=sp.hstack([_times(ramp, dow < 5), _times(ramp, dow >= 5)]))
        lo, hi = np.where(dow[:, None] >= 5, *[np.array([w]) for w in MARKET_HOURS[::-1]]).T
        is_open = (s.h >= lo) & (s.h < hi)
        near = lambda Q: np.any([np.hypot(Q[:, 0] - x, Q[:, 1] - y) < r for x, y, r in MARKETS], axis=0)
        s.market_pick, s.market_drop = is_open * near(s.A) * 1., is_open * near(s.B) * 1.
        s.o.update(rest_partner=_onehot(d.k_rclc.astype(str).values + d.partner.astype(str).values.astype(object)))
        s.days = pd.factorize(s.day)[1]
        s.bike = (d.veh.astype(str) == "bicycle").values * 1.         # bad days hit every cyclist differently
        s.harm = [f(2 * np.pi * j * s.h / 24) for j in (1, 2, 3, 4) for f in (np.sin, np.cos)]
        g = geometry(d)
        s.geo = [_z(g[c]) for c in g.columns]
        s.work = [_z(np.log1p(np.nan_to_num(d[c].values.astype(float), nan=0).clip(0))) for c in WORK_COLS]
        s.hop = np.nan_to_num(d.hop1.values.astype(float), nan=5.).clip(.05, 20)
        s.ago = pd.cut(np.nan_to_num(d.ago1.values.astype(float), nan=1e6), [-1, 10, 20, 30, 40, 50, 60, 80, 120, 240, 1e9], labels=False)
        s.use_buildings, s.slow_drop = True, None
        s.set_shift(None)
        s._slow_rider_at = 14 + len(s.geo) + 3        # position of the rider x slow-day columns in ride_block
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
        s.fest = np.isin(s.day, s.fest_days).astype(float)          # used to fit coefficients
        grid = np.arange(0, 301, 5)
        normal = ~np.isin(s.day, s.fest_days) & ev
        usual = np.r_[0, np.cumsum(np.histogram(mod[normal] - 1020, bins=grid)[0] / (len(ct) - len(s.fest_days)))]
        lo = np.zeros(s.n)
        for _, i in pd.Series(np.arange(s.n)).groupby(s.day).indices.items():      # used to predict: only orders placed before
            seen = np.searchsorted(np.sort(mod[i][ev[i]]), mod[i], side="left")
            lo[i] = seen * np.log(FEST_VOLUME) - (FEST_VOLUME - 1) * np.interp(np.clip(mod[i] - 1020, 0, 300), grid, usual)
        lo += np.log(FEST_PRIOR / (1 - FEST_PRIOR))
        s.fest_lo = lo
        s.late = 1. - ev                                   # the rest of a festival day is a little slow as well

    def _curve(s, M):
        return sp.hstack([_times(M, b) for b in s.harm])

    def ride_block(s, slow, fest):
        o, R = s.o, RIDGE
        L = np.log(np.maximum(s.route["path"], .15))
        c = L - L.mean()
        b = [(_col(np.ones(s.n)), 1e-3), (_col(L), 1e-3), (_col(fest * (1 - s.late)), 10), (o["veh"], 5), (_times(o["veh"], c), R["veh_dist"]),
             (o["rider"], R["rider"]), (s._curve(o["rider"]), R["rider_hour"]), (_times(o["rider"], c), R["rider_dist"]),
             (o["ramp"], R["clock"]), (o["ramp_we"], R["clock_we"]), (o["veh_hour"], 40), (_col(s.route["cross"]), 50),
             (_col(s.shift), R["shift"]), (_times(o["rider"], s.shift), R["rider_shift"])] + [(q, 50) for q in s.geo]
        if slow is None:        # first pass: one free level per day, only to find out which days are slow
            return b + [(o["day"], R["day"]), (o["day_veh"], R["day_veh"])]
        return b + [(_col(slow), .1), (_times(o["veh"], slow), R["slow_veh"]), (_times(o["hour"], slow), R["slow_hour"]),
                    (_times(o["rider"], slow * s.bike), R["slow_bike"]), (o["day"], R["day2"])]

    def kitchen_block(s, fest):
        o, R = s.o, RIDGE
        dinner = (s.h >= DINNER[0]) & (s.h < DINNER[1])
        return [(_col(np.ones(s.n)), 1e-3), (o["rest"], R["rest"]), (_times(o["rest"], dinner), R["rest_dinner"]), (o["rest_partner"], R["rest_partner"]), (o["items"], 10),
                (o["half"], R["clock"]), (o["we"], R["clock_we"]), (o["cuisine"], 10), (o["dow"], 50), (_col(fest * (1 - s.late)), 5)] + \
               [(w, 50) for w in s.work]

    def add_block(s, slow, fest):
        o, R = s.o, RIDGE
        return [(_col(np.ones(s.n)), 1e4), (_col(slow), .1), (o["partner"], .3), ((o["building"], R["building"] if s.use_buildings else 1e6) if s.slow_drop is None else (_col(s.slow_drop), .1)), (_col(fest * (1 - s.late)), 1.), (_col(fest * s.late), 1.), (o["pay"], 1.), (_col(s.market_pick), .1), (_col(s.market_drop), .1), (_col(s.first), .1)]

    def design(s, slow, fest):
        B = [s.ride_block(slow, fest), [(s.reach, None)], s.kitchen_block(fest), s.add_block(np.zeros(s.n) if slow is None else slow, fest)]
        X = [sp.hstack([b for b, _ in q]).tocsr() for q in B]
        lam = np.concatenate([s.reach_lam if l is None else np.full(b.shape[1], float(l)) for q in B for b, l in q])
        return X, lam

    @staticmethod
    def parts(X, t):
        """minutes of the ride, of reaching the restaurant, of the kitchen (all exp of a linear form), and the added rest"""
        c = np.cumsum([0] + [x.shape[1] for x in X])
        return [np.exp(np.clip(X[i] @ t[c[i]:c[i + 1]], -8, 6)) for i in range(3)] + [RIDGE["start"] + X[3] @ t[c[3]:]]

    @staticmethod
    def wait(P):
        """The food is cooked while the rider is on the way, so the ride starts at the later of the two. A smooth maximum,
        because both times are uncertain."""
        m = np.maximum(P[1], P[2])
        return m * ((P[1] / m) ** SMOOTH + (P[2] / m) ** SMOOTH) ** (1 / SMOOTH)

    @staticmethod
    def slopes(P):
        """d total / d log(ride, reach, kitchen)"""
        w = City.wait(P)
        return P[0], w * (P[1] / w) ** SMOOTH, w * (P[2] / w) ** SMOOTH

    @staticmethod
    def total(P):
        return P[0] + City.wait(P) + P[3]

    def _fit(s, X, lam, a, ya, iters):
        """Ridge + pseudo-Huber loss in noise units. L-BFGS on rescaled parameters; no randomness."""
        Xa = [x[a] for x in X]
        XT = [x.T.tocsr() for x in Xa]
        sq = [x.multiply(x).T.tocsr() for x in Xa]
        c = np.cumsum([0] + [x.shape[1] for x in X])
        t = np.zeros(c[-1])
        t[0], t[1], t[c[1]], t[c[2]], t[c[3]] = np.log(4.), .8, np.log(8.), np.log(14.), 0.
        for it in (150, iters):
            P = s.parts(Xa, t)
            W = np.sqrt(SD0 ** 2 + (SD1 * np.maximum(s.total(P), 5.)) ** 2)
            D = s.slopes(P)
            sc = 1 / np.sqrt(np.concatenate([sq[i] @ (D[i] / W) ** 2 for i in range(3)] + [sq[3] @ (1 / W ** 2)]) + lam)

            def f(u):
                t = u * sc
                P = s.parts(Xa, t)
                D = s.slopes(P)
                e = (s.total(P) - ya) / W / 2.5
                q = np.sqrt(1 + e * e)
                dS = 2.5 * e / q / W
                g = np.concatenate([XT[i] @ (dS * D[i]) for i in range(3)] + [XT[3] @ dS]) + lam * t
                return 6.25 * (q - 1).sum() + .5 * (lam * t * t).sum(), g * sc
            t = minimize(f, t / sc, jac=True, method="L-BFGS-B", options=dict(maxiter=it, maxcor=20, ftol=1e-7)).x * sc
        return t

    def judge_buildings(s, X, t, a, y):
        """A drop point is either normal or slow (about 8 minutes more, long lifts or gates), nothing in between. Expected
        extra minutes per building, given the leftovers of its training orders."""
        t = t.copy()
        R = sum(x.shape[1] for x in X[:3]) + 2 + s.o["partner"].shape[1]
        t[R:R + (s.o["building"].shape[1] if s.slow_drop is None else 1)] = 0
        S = s.total(s.parts(X, t))[a]
        W = np.sqrt(1.5 ** 2 + (.085 * np.maximum(S, 5.)) ** 2)
        k = s.rider[a]
        r = (y - S) / W
        sc = (r - pd.Series(r).groupby(k).transform("median")).abs().groupby(k).transform("median").values * 1.4826      # erratic riders say little
        W = W * np.maximum(sc, 1.)
        b, names = pd.factorize(s.building)
        prior = np.where((np.bincount(b) >= BIG) & (names != "single"), SLOW_DROP[0], .002)
        r, w0, q = y - S, 1 / W ** 2, np.ones(len(a))
        lev, slow = 0., np.zeros(len(names))
        for _ in range(12):
            fit = lev + slow[b[a]]
            w = w0 / (1 + ((r - fit) / W / 3) ** 2)
            A, B = np.bincount(b[a], w * (r - lev), len(names)), np.bincount(b[a], w, len(names))
            m0, sd = SLOW_DROP[1], SLOW_DROP[2]
            v = 1 / (B + 1 / sd ** 2)
            m = (A + m0 / sd ** 2) * v
            lo = np.log(prior / (1 - prior)) + .5 * np.log(v / sd ** 2) + .5 * (m * m / v - m0 ** 2 / sd ** 2)
            p = 1 / (1 + np.exp(-np.clip(lo, -30, 30)))
            slow = np.where(names == "single", 0., p * m)
            fast = p[b[a]] < .05
            lev = np.average((r - slow[b[a]])[fast], weights=w[fast])
        s.p_drop = pd.Series(p, names)
        return slow[b]

    def find_shifts(s, X, t, a, y):
        """Every rider works a six-hour shift that starts at 7, 9, 11, 16, 18 or 22. In it they ride faster, and their
        first order takes a few minutes longer. Pick the start that explains the rider's training minutes best."""
        t, R = t.copy(), 0
        for k, (b, _) in enumerate(s.ride_block(None if s.start is None else s.slow, s.fest)):
            if k in (6, 12, 13):                   # judge without what an earlier round gave to shifts
                t[R:R + b.shape[1]] = 0
            R += b.shape[1]
        if s.start is not None:
            s.set_shift(None)
            X = s.design(s.slow, s.fest)[0]
        P = [q[a] for q in s.parts(X, t)]
        S = s.total(P)
        W = np.sqrt(SD0 ** 2 + (SD1 * S) ** 2)
        r = (y - S) / W
        g = P[0] / W
        s.starts, evidence = {}, {}
        rows = pd.Series(np.arange(len(a))).groupby(s.rider[a]).indices
        first = {u: s.first_of_shift(np.full(s.n, float(u))) for u in STARTS}
        for k in np.unique(s.rider):
            LL = np.zeros(len(STARTS))
            i = rows.get(k, np.zeros(0, int))
            sc = max(1.4826 * np.median(np.abs(r[i] - np.median(r[i]))), 1.) if len(i) else 1.
            for j, u in enumerate(STARTS):
                if len(i):
                    rel = (s.h[a[i]] - u) % 24
                    x = r[i] - np.where(rel < SHIFT, -.13, 0) * g[i] - 3. * first[u][a[i]] / W[i]
                    lev = 0.
                    for _ in range(4):           # the rider's own level, robustly
                        q = 1 / (1 + ((x - lev * g[i]) / sc / 2) ** 2)
                        lev = (q * g[i] * x).sum() / ((q * g[i] ** 2).sum() + 25)
                    LL[j] -= 2.5 * np.log1p(((x - lev * g[i]) / sc) ** 2 / 4).sum()
            s.starts[k], evidence[k] = STARTS[LL.argmax()], np.sort(LL)[-1] - np.sort(LL)[-2]
        s.shift_table = pd.DataFrame({"start": pd.Series(s.starts), "evidence": pd.Series(evidence)})
        return pd.Series(s.rider).map(s.starts).values.astype(float)

    def first_of_shift(s, start):
        """1 for a rider's first order since their latest shift began, even if it comes after the shift. Uses only the times of the rider's earlier orders."""
        rel = (s.tmin / 60 - start) % 24
        since = np.nan_to_num(s.d.ago1.values.astype(float), nan=1e6) / 60      # hours since the rider's previous order
        return (since > rel).astype(float)

    def set_shift(s, start):
        s.start = start
        if start is None:
            s.shift, s.first = np.zeros(s.n), np.zeros(s.n)
        else:
            rel = (s.tmin / 60 - start) % 24
            s.shift = np.where(rel < SHIFT, 1., np.where(rel < SHIFT + SHIFT_EDGE, .4, 0.))
            s.first = s.first_of_shift(start)
        s._set_reach()

    def _set_reach(s):
        # where the rider comes from: distance to the last drop, by situation. A rider back from a long break starts anew
        fresh = (s.first > 0) & (s.ago >= 9)
        state = np.where(fresh, 4, np.where(s.first > 0, 3, np.where(s.ago >= 9, 2, np.where(s.shift > 0, 1, 0))))
        near = np.digitize(s.hop, HOPS)
        n = len(HOPS) + 1
        s.reach = sp.hstack([_col(np.ones(s.n)), _col(np.log(s.hop) * ~fresh), _onehot(s.ago), _dummies(state, 5), _dummies(state * n + near, 5 * n)]).tocsr()
        s.reach_lam = np.r_[1e-3, 4, np.full(s.reach.shape[1] - 2, 4.)]

    def fit(s, a, y, quick=False):
        """a: row numbers of the training orders to learn from, y: their minutes."""
        z = np.zeros(s.n)
        s.slow_drop = None
        s.set_shift(None)
        X, lam = s.design(None, z)
        t = s._fit(X, lam, a, y, 250)
        nd, nv = s.o["day"].shape[1], s.o["day_veh"].shape[1]
        lev = pd.Series(t[X[0].shape[1] - nv - nd:X[0].shape[1] - nv], s.days)
        s.slow_days = sorted(lev.index[lev > .2])
        if quick:
            P = s.parts(X, t)
            s.fitted = P[0], s.wait(P), P[3]
            return s
        s.set_shift(s.find_shifts(X, t, a, np.asarray(y, float)))
        s.slow = np.isin(s.day, s.slow_days).astype(float)
        X, lam = s.design(s.slow, s.fest)
        for _ in range(ROUNDS):
            before = s.start
            s.set_shift(s.find_shifts(X, s._fit(X, lam, a, y, 250), a, np.asarray(y, float)))
            s.changed = len(np.unique(s.rider[before != s.start]))
            X, lam = s.design(s.slow, s.fest)
        if s.use_buildings:
            for _ in range(2):
                s.slow_drop = s.judge_buildings(X, s._fit(X, lam, a, y, 250), a, np.asarray(y, float))
                X, lam = s.design(s.slow, s.fest)
        s.t, s.a, s.y = s._fit(X, lam, a, y, 700), a, np.asarray(y, float)
        s.nride = X[0].shape[1]
        return s

    def with_riders(s, d):
        """The fitted equation with other riders for the orders (table d): each rider keeps the traits learned in `fit`."""
        names, start = pd.unique(s.rider), pd.Series(s.starts)
        c = pd.Index(names).get_indexer(d.k_tid.values.astype(str))
        i = np.flatnonzero(c >= 0)                    # a rider without any learned trait counts as average
        s.d, s.rider = d, d.k_tid.values.astype(str)
        s.o["rider"] = sp.csr_matrix((np.ones(len(i)), (i, c[i])), shape=(s.n, len(names)))
        s.hop = np.nan_to_num(d.hop1.values.astype(float), nan=5.).clip(.05, 20)
        s.ago = pd.cut(np.nan_to_num(d.ago1.values.astype(float), nan=1e6), [-1, 10, 20, 30, 40, 50, 60, 80, 120, 240, 1e9], labels=False)
        s.set_shift(pd.Series(s.rider).map(start).fillna(start.mode()[0]).values.astype(float))
        return s

    def average_rider(s):
        """Ride and fixed minutes of every order for an average rider, on the day's true state (only to learn riders)."""
        t, o, R = s.t.copy(), s.o, 0
        for k, (b, _) in enumerate(s.ride_block(s.slow, s.fest)):
            if k in (5, 6, 7, 12, 13) or k == s._slow_rider_at:
                t[R:R + b.shape[1]] = 0
            R += b.shape[1]
        first, s.first = s.first, np.zeros(s.n)            # nor is anyone starting a shift
        s._set_reach()
        P = s.parts(s.design(s.slow, s.fest)[0], t)
        s.first = first
        s._set_reach()
        return P[0], s.wait(P) + P[3]

    def _so_far(s, values):
        """For every order: the sum of `values` over the training orders of the same day delivered before it was placed.
        This is the only way today's deliveries reach a prediction. Returns the sums and the number of deliveries."""
        end, day = s.tmin[s.a] + s.y, s.day[s.a]
        q = np.argsort(end, kind="mergesort")
        out, seen = np.zeros((s.n, values.shape[1])), np.zeros(s.n)
        g_rows = pd.Series(q).groupby(day[q]).indices
        for k, i in pd.Series(np.arange(s.n)).groupby(s.day).indices.items():
            if k in g_rows:
                g = q[g_rows[k]]
                n = np.searchsorted(end[g], s.tmin[i], side="left")
                out[i], seen[i] = np.vstack([np.zeros(values.shape[1]), np.cumsum(values[g], 0)])[n], n
        return out, seen

    def _slow_chance(s, S0, S1):
        """Chance that today is a slow day, from today's deliveries so far."""
        y, sd = s.y, lambda v: 1.15 * np.sqrt(SD0 ** 2 + (SD1 * v) ** 2)
        ll = lambda v: -np.log(sd(v)) - 3 * np.log1p(((y - v) / sd(v)) ** 2 / 5)
        lo = np.log(SLOW_PRIOR / (1 - SLOW_PRIOR)) + s._so_far(np.clip(ll(S1[s.a]) - ll(S0[s.a]), -4, 4)[:, None])[0][:, 0]
        return 1 / (1 + np.exp(-np.clip(lo, -30, 30)))

    def _festival_chance(s, t):
        """Chance that today is a festival, for every order: from the orders placed so far this evening, and from how late
        the orders delivered so far today were (the whole day runs slightly late)."""
        time = lambda r, q: np.maximum(s.total(s.parts(s.design(np.full(s.n, r), np.full(s.n, q))[0], t)), 1.)
        S0, S1, F0 = time(0., 0.), time(1., 0.), time(0., 1.)
        p = s._slow_chance(S0, S1)
        up, llr = np.clip(F0 - S0, 0, 6)[s.a], []
        for S in (S0[s.a], S1[s.a]):
            sd = 1.25 * np.sqrt(SD0 ** 2 + (SD1 * S) ** 2)
            llr.append(np.where(s.late[s.a] > 0, (np.clip(s.y - S, -2.5 * sd, 2.5 * sd) * up - up ** 2 / 2) / sd ** 2, 0.))
        ev = s._so_far(np.column_stack(llr))[0]
        lo = s.fest_lo + (1 - p) * ev[:, 0] + p * ev[:, 1]
        return 1 / (1 + np.exp(-np.clip(lo, -30, 30)))

    def predict(s):
        """Every order, with today's state inferred from the past only. Returns a feature table."""
        t = s.t.copy()
        t[s.nride - s.o["day"].shape[1]:s.nride] = 0            # no per-day level may leak into a prediction
        s.p_fest = s._festival_chance(t)
        P0, P1 = [s.parts(s.design(np.full(s.n, r), s.p_fest)[0], t) for r in (0., 1.)]
        S0, S1 = np.maximum(s.total(P0), 1.), np.maximum(s.total(P1), 1.)
        a, y, was = s.a, s.y, s.slow[s.a] > 0
        # the loss is robust, so riders with many very slow orders are pulled to their typical ride; bring them to their mean
        # (a lasting trait of the rider, learned from all training orders)
        S, ride = np.where(was, S1[a], S0[a]), np.where(was, P1[0][a], P0[0][a])
        w = 1 / (SD0 ** 2 + (SD1 * S) ** 2)
        q = pd.DataFrame({"k": s.rider[a], "n": w * ride * (y - S), "d": w * ride ** 2}).groupby("k").sum()
        adj = pd.Series(s.rider).map(q.n / (q.d + 30)).fillna(0).values
        # today's state, from today's deliveries so far
        p = s._slow_chance(S0, S1)
        share = (P0[0] / S0)[a]
        late = [share * np.clip(np.log(y / v[a]), -.4, .4) for v in (S0, S1)]
        c, seen = s._so_far(np.column_stack(late + [share ** 2]))
        drift = ((1 - p) * c[:, 0] + p * c[:, 1]) / (c[:, 2] + .13 ** 2 / .04 ** 2)
        ride = ((1 - p) * P0[0] + p * P1[0]) * (1 + adj) * np.exp(drift)
        add = (1 - p) * P0[3] + p * P1[3]
        kitchen = P0[2]
        return pd.DataFrame({"eq": ride + add + s.wait(P0), "eq_ride": ride, "eq_add": add, "eq_kitchen": kitchen, "eq_reach": P0[1], "eq_slow": p,
                             "eq_drift": drift, "eq_seen": np.log1p(seen), "eq_adj": adj, "eq_fest": s.p_fest,
                             "eq_since_shift": (s.tmin / 60 - s.start) % 24, "eq_first": s.first, "eq_slow_drop": s.slow_drop,
                             "eq_market": s.market_pick + 2 * s.market_drop})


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
