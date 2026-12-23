"""Second pass of the rider tracker: also use each rider's riding speed in the training orders.

Movement links a rider's orders within a day, but between days it is weak, and partner B rounds ratings to 0.5, which
hides the rating wave. Riders differ in speed (and in the hours of their shift), and the city equation knows how long
every ride should take for an average rider. So the training orders tell us how fast "this" person rides, which links
their days together.

No leak: only the training orders passed in are used, and every training order is assigned by a pass in which its own
delivery time was hidden (5 blocks), which is the situation of a test order.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from multiprocessing import get_context
import numpy as np, pandas as pd
from rider_tracker import GE, Move, rll_of, fit_wave, CLEAN

STARTS, SHIFT = (7, 9, 11, 16, 18, 22), 5.75
FASTER, BUSY = -.155, 2.2            # rides are 14% shorter inside the shift, and orders come 2.2 times as often
FIRST = 3.                           # extra minutes of a rider's first order since their latest shift began
SPEED_SD = .22            # how much riders differ in log speed
_G = {}


def _init(g):
    _G.update(g)


def beam(t, A, B, K, M, home, extra, width, late=None, since=None):
    """Most likely split of time-ordered orders into K riders. Unlike the first pass, every rider pays for idle time as it
    goes by, so a rider who quietly stops taking orders is not free (that bias merged several riders into one).
    extra: evidence of order i under rider k; late: the same if it is the rider's first order of the shift, which is the
    case when the rider's last order is older than `since` minutes."""
    n, step = len(t), _stepper(t, A, B, K, M, home, width)
    state, tot = (np.full((1, K), -1), np.zeros(1)), 0.
    par, lab = np.zeros((n, width), np.int32), np.zeros((n, width), np.int16)
    for i in range(n):
        state, pa, k, gain = step(i, state, extra[i], None if late is None else late[i], None if since is None else since[i])
        tot += gain
        par[i, :len(pa)], lab[i, :len(pa)] = pa, k
    path, j = np.zeros(n, np.int16), 0
    for i in range(n - 1, -1, -1):
        path[i], j = lab[i, j], par[i, j]
    return path, None, tot


def _stepper(t, A, B, K, M, home, width):
    """One step of the beam: add order i to every split that is still in the running and keep the best ones."""
    bg = -((A[:, None] - home[None]) ** 2).sum(2) / (2 * M.bs ** 2) - np.log(2 * np.pi * M.bs ** 2)
    BB, tt, ns = np.vstack([B, [0, 0]]), np.append(t, t[0] - 300.), np.log(2 * np.pi * M.s ** 2)

    def step(i, state, extra, late, since):
        last, score = state
        gap = t[i] - tt[last]
        b = np.searchsorted(GE, gap)
        cost = M.H0[b] + M.h[b] * (gap - M.lo[b])
        if i:
            g = np.maximum(t[i - 1] - tt[last], 0)
            c = np.searchsorted(GE, g)
            cost = cost - M.H0[c] - M.h[c] * (g - M.lo[c])
        d2 = ((A[i] - BB[last]) ** 2).sum(2)
        ll = np.where(last < 0, bg[i], np.logaddexp(M.lw[b] - d2 / (2 * M.s ** 2) - ns, M.l1[b] + bg[i])) + M.lh[b] + (extra if late is None else np.where(gap > since, late, extra))
        S = (score[:, None] - cost.sum(1)[:, None] + ll).ravel()
        m = min(width * 3, len(S))
        top = np.argpartition(-S, m - 1)[:m]
        top = top[np.argsort(-S[top], kind="stable")]
        pa, k = top // K, top % K
        nl = last[pa].copy()
        nl[np.arange(m), k] = i
        _, u = np.unique(nl, axis=0, return_index=True)
        u = np.sort(u)[:width]
        ss = S[top][u]
        return (nl[u], ss - ss[0]), pa[u], k[u], ss[0]
    return step


def _harm(t):
    """inside the shift that starts at 7, 9, 11, 16, 18, 22?"""
    h = (t % 1440) / 60
    return np.stack([((h - u) % 24 < SHIFT).astype(float) for u in STARTS], 1)


def _busy(H, th):
    """Who is likely to get an order at this hour: riders in their shift get about twice as many."""
    f = 1 + (BUSY - 1) * (H @ (th[:, 1:].T != 0))
    return np.log(f / f.mean(1, keepdims=True))


def _evidence(t, y, base, ride, th, err):
    """extra, late, since for `beam`"""
    H = _harm(t)
    rel = ((t / 60)[:, None] - np.array(STARTS)) % 24
    u = th[:, 1:].argmin(1)                       # each rider's shift
    since = np.where(rel[:, u] < SHIFT, rel[:, u] * 60, np.inf)
    L, busy = _speed_ll(y, base, ride, H, th, err), _busy(H, th)
    return L + busy, _speed_ll(y, base + FIRST, ride, H, th, err) + busy, since


def _speed_ll(y, base, ride, H, th, err):
    """log likelihood of each order's minutes under each rider; unknown minutes give 0."""
    out = np.zeros((len(y), len(th)))
    ok = np.isfinite(y)
    yy, bb, rr = y[ok], base[ok], ride[ok]
    for k, c in enumerate(th):
        m = np.exp(np.clip(c[0] + H[ok] @ c[1:], -1.5, 1.5))
        if err[k]:                      # erratic rider: 70% ordinary rides, 30% about five times slower
            parts = []
            for w, f in ((.7, .45), (.3, 2.25)):
                mu = bb + rr * m * f
                sd = np.sqrt(1.6 ** 2 + (.087 * mu) ** 2)
                parts.append(np.log(w) - np.log(sd) - .5 * ((yy - mu) / sd) ** 2)
            L = np.logaddexp(*parts)
        else:
            mu = bb + rr * m
            sd = np.sqrt(1.6 ** 2 + (.087 * mu) ** 2)
            L = -np.log(sd) - .5 * ((yy - mu) / sd) ** 2
        out[ok, k] = np.logaddexp(L, np.log(.02) - np.log(40.))       # a few orders fit nobody
    return out


def _speed_fit(t, y, base, ride, H):
    """One rider's log speed and shift; also decides whether the rider is erratic."""
    n = np.zeros(1 + len(STARTS))
    ok = np.isfinite(y)
    if ok.sum() < 15:
        return n, False
    yy, rr, best, gap = y[ok], ride[ok], None, np.r_[np.inf, np.diff(t)]
    late = [base + FIRST * (gap > (t / 60 - u) % 24 * 60) for u in STARTS]
    for err, f in ((False, 1.), (True, .45)):
        for u in range(len(STARTS)):
            c, bb = n.copy(), late[u][ok]
            c[1 + u] = FASTER
            r1 = rr * np.exp(FASTER * H[ok, u]) * f
            x = np.log(max(np.median((yy - bb) / r1), .2))
            for _ in range(6):
                rd = r1 * np.exp(x)
                sd = np.sqrt(1.6 ** 2 + (.087 * (bb + rd)) ** 2)
                z = (yy - bb - rd) / sd
                w = 1 / (1 + (z / 2.5) ** 2) / sd ** 2
                x = np.clip(x + ((rd * w * (yy - bb - rd)).sum() - x / SPEED_SD ** 2) / ((rd * rd * w).sum() + 1 / SPEED_SD ** 2), -1.5, 1.5)
            c[0] = x
            L = _speed_ll(y, late[u], ride, H, [c], [err]).sum() - .5 * (x / SPEED_SD) ** 2 - 5 * err
            if best is None or L > best[0]:
                best = (L, c, err)
    return best[1], best[2]


def _solve(t, A, B, y, base, ride, r, step, K, M, seed, lab=None, iters=10, width=12):
    rng = np.random.default_rng(seed)
    n, H = len(t), _harm(t)
    cg = np.arange(r.min() - step / 2, r.max() + step / 2 + 1e-9, step / 10)
    home = A.mean(0) + rng.normal(0, 2, (K, 2))
    if lab is None:        # start: random speeds and rating centres
        q = np.quantile(r + rng.uniform(-step / 2, step / 2, n), (np.arange(K) + rng.uniform(.2, .8, K)) / K)
        W = np.c_[q, rng.uniform(0, 2 * np.pi, K)]
        th, err = np.c_[rng.permutation(np.linspace(-.3, .3, K)) + rng.normal(0, .05, K), FASTER * np.eye(6)[rng.integers(0, 6, K)]], np.zeros(K, bool)
    else:
        W, th, err = np.zeros((K, 2)), np.zeros((K, 7)), np.zeros(K, bool)
    best, old = None, -1e18
    for it in range(iters):
        if lab is not None or it > 0:
            path = lab if (it == 0) else path
            for k in range(K):
                m = path == k
                if m.sum() > 15:
                    home[k], W[k] = A[m].mean(0), fit_wave(r[m], t[m] / 1440, step, cg)
                    th[k], err[k] = _speed_fit(t[m], y[m], base[m], ride[m], H[m])
                elif it > 0:
                    th[k], W[k] = np.r_[rng.normal(0, .25), FASTER * np.eye(6)[rng.integers(6)]], (rng.choice(r), rng.uniform(0, 2 * np.pi))
        E, late, since = _evidence(t, y, base, ride, th, err)
        rate = rll_of(r, t / 1440, W, step)
        path, _, tot = beam(t, A, B, K, M, home, rate + E, width, rate + late, since)
        if best is None or tot > best[0]:
            best = (tot, path.copy(), home.copy(), W.copy(), th.copy(), err.copy())
        if tot - old < 2 and it > 2:
            break
        old = tot
    return best


def _one(job):
    k, i, K, seed, lab = job
    G = _G
    step = .1 if k[0] == "A" else .5
    b = _solve(*(G[c][i] for c in ("t", "A", "B", "y", "base", "ride", "r")), step, K, G["M"], seed, lab)
    used = len(np.unique(b[1]))
    return k, b[0] - 30 * used, b


def _shuffle(path, seed):
    """Mix up the orders of two or three riders: merge them and split them again at random, sometimes into one more or less."""
    rng = np.random.default_rng(seed)
    lab = pd.factorize(path)[0]
    K = lab.max() + 1
    pick = rng.choice(K, min(K, int(rng.integers(2, 4))), replace=False)
    parts = max(1, len(pick) + int(rng.choice([-1, 0, 0, 0, 1])))
    m = np.isin(lab, pick)
    names = list(pick) + [K]
    # keep runs of 40 orders together, so that each part starts with some of the same rider's days
    run = np.cumsum(m)[m] // 40
    lab = lab.copy()
    keep = rng.random(m.sum()) < .5            # half of the orders stay where they were
    new = np.array(names)[rng.integers(0, parts, run.max() + 1)][run]
    lab[m] = np.where(keep & (parts >= len(pick)), lab[m], new)
    return pd.factorize(lab)[0]


def _final(job):
    """Assign with the winner's parameters: block 0..4 hides the delivery times of the orders in that block (`slot`), block
    -1 hides none."""
    k, i, b, slot, block, noise, seed = job
    G = _G
    y = G["y"][i].copy()
    if block >= 0:
        y[slot == block] = np.nan
    t, A, B, r = (G[c][i] for c in ("t", "A", "B", "r"))
    rate = rll_of(r, t / 1440, b[3], .1 if k[0] == "A" else .5)
    E, late, since = _evidence(t, y, G["base"][i], G["ride"][i], b[4], b[5])
    if noise:
        g = np.random.default_rng([seed, block + 1]).gumbel(0, noise, E.shape)
        E, late = E + g, late + g
    return k, i, block, beam(t, A, B, len(b[4]), G["M"], b[2], rate + E, 30, rate + late, since)[0]


PAST_CUT, PAST_LOOK = 60., 480.        # minutes


def _past(job):
    """Assign every order with the winner's parameters (each rider's lasting traits), using only delivery times that were
    known when the order was placed: the day is cut into hours, and the orders of an hour are assigned with the minutes of
    orders delivered before that hour began. Later orders, up to 8 hours on, count with their input columns only."""
    k, i, b, noise, seed = job
    G = _G
    t, A, B, r, y, base, ride = (G[c][i] for c in ("t", "A", "B", "r", "y", "base", "ride"))
    rate = rll_of(r, t / 1440, b[3], .1 if k[0] == "A" else .5)
    if noise:
        rate = rate + np.random.default_rng([seed, 0]).gumbel(0, noise, rate.shape)
    (E1, L1, since), (E0, L0, _) = [_evidence(t, v, base, ride, b[4], b[5]) for v in (y, np.full(len(y), np.nan))]
    E1, L1, E0, L0 = [rate + v for v in (E1, L1, E0, L0)]
    n, K, width = len(t), len(b[4]), 30
    step, state, saved, back = _stepper(t, A, B, K, G["M"], b[2], width), (np.full((1, K), -1), np.zeros(1)), [], []
    for q in range(n):                                   # all delivery times; only states before the cut are ever used below
        saved.append(state)
        state, pa, c, _ = step(q, state, E1[q], L1[q], since[q])
        back.append((pa, c))
    whole, j = np.zeros(n, np.int16), 0
    for q in range(n - 1, -1, -1):
        whole[q], j = back[q][1][j], back[q][0][j]
    end, hour, path = np.where(np.isfinite(y), t + y, -np.inf), t // PAST_CUT, np.zeros(n, np.int16)
    for h in np.unique(hour):
        i0, i1 = np.searchsorted(hour, h), np.searchsorted(hour, h, "right")
        open_ = np.flatnonzero(end[:i0] >= h * PAST_CUT)              # on the road at the cut: their minutes are not known yet
        q0, q1 = open_[0] if len(open_) else i0, np.searchsorted(t, t[i1 - 1] + PAST_LOOK, "right")
        state, back = saved[q0], []
        for q in range(q0, q1):
            e, l = (E1, L1) if end[q] < h * PAST_CUT else (E0, L0)
            state, pa, c, _ = step(q, state, e[q], l[q], since[q])
            back.append((pa, c))
        j = 0
        for q in range(q1 - 1, i0 - 1, -1):
            pa, c = back[q - q0]
            if q < i1:
                path[q] = c[j]
            j = pa[j]
    return k, i, whole, path


def _setup(d, minutes, base, ride):
    t = d.tmin.values.astype(float)
    A, B = np.c_[d.restaurant_lat * 111, d.restaurant_lon * 106.4], np.c_[d.drop_lat * 111, d.drop_lon * 106.4]
    g0 = (d.partner + "_" + d.veh + "_" + d.rider_age.fillna(-1).astype(int).astype(str)).values.astype(str)
    rows = {k: (lambda i: i[np.argsort(t[i], kind="stable")])(np.where(g0 == k)[0]) for k in np.unique(g0)}
    G = dict(t=t, A=A, B=B, r=d.rider_rating.values, y=minutes, base=base, ride=ride, M=Move([(t[rows[k]], A[rows[k]], B[rows[k]]) for k in CLEAN]))
    return t, G, rows


def _number(out, rows, groups):
    """Number each group's riders by first appearance, so equal splits get equal names."""
    for k in groups:
        i = rows[k]
        out[i] = [f"{k}_{x}" for x in pd.factorize(out[i])[0]]


def recover_with_speed(d, first, minutes, base, ride, groups=None, starts=6, shuffles=6, workers=4, verbose=True):
    """first: riders from recover_riders. minutes: delivery minutes, NaN for every order that must not be used.
    base, ride: the equation's minutes for an average rider, split into the fixed part and the ride."""
    t, G, rows = _setup(d, minutes, base, ride)
    groups = groups or [k for k in rows if not k.startswith("C")]
    jobs = []
    for k in groups:
        i = rows[k]
        lab = pd.factorize(first[i])[0]
        K0 = max(1, round(len(i) / 900))
        jobs.append((k, i, lab.max() + 1, 0, lab))
        for K in range(max(1, K0 - 1), K0 + 3):
            jobs += [(k, i, K, 100 * K + s, None) for s in range(1 if K == 1 else 3 * starts if k.endswith("-1") else starts)]
    jobs.sort(key=lambda j: -len(j[1]) * j[2])
    out = np.asarray(first).astype(object).copy()
    with get_context("spawn").Pool(workers, _init, (G,)) as pool:
        best = {}
        for k, s, b in pool.imap(_one, jobs):          # in order: with near ties, the first to finish must not decide
            if verbose and k in ("B_scooter_-1", "B_motorcycle_-1"):
                print("  ", k, "K", len(b[4]), "score", round(s), "sizes", np.bincount(b[1]).tolist(), "speeds", np.exp(b[4][:, 0]).round(2).tolist(), "erratic", b[5].astype(int).tolist(), flush=True)
            if k not in best or (s, -len(b[4])) > (best[k][0], -len(best[k][1][4])):
                best[k] = (s, b)
        # partner B hides some ages, which leaves two large mixed groups: keep reshuffling two or three of their riders
        hard = [k for k in groups if k.endswith("-1") and best[k][1][1].max() > 1]
        for turn in range(shuffles):
            jobs = [(k, rows[k], None, 0, _shuffle(best[k][1][1], 1000 * turn + s)) for k in hard for s in range(8)]
            jobs = [(k, i, lab.max() + 1, 0, lab) for k, i, _, _, lab in jobs]
            for k, s, b in pool.imap(_one, jobs):
                if s > best[k][0]:
                    best[k] = (s, b)
            if verbose:
                print("  shuffle", turn, {k: round(best[k][0]) for k in hard}, flush=True)
        fin = [(k, rows[k], best[k][1], rows[k] % 5, q, 0, 0) for k in groups for q in range(-1, 5)]
        for k, i, block, path in pool.imap(_final, fin):
            known = np.isfinite(minutes[i])
            m = (~known) if block < 0 else (known & (i % 5 == block))
            out[i[m]] = [f"{k}_{x}" for x in path[m]]
    _number(out, rows, groups)
    return out.astype(str)


def other_splits(d, first, minutes, base, ride, members=9, noise=.3, turns=3, near=40., workers=4, past_only=False):
    """Other splits that are nearly as likely as `first`. Which rider took an order is sometimes unclear, most of all for
    partner B's riders without an age, so predictions are averaged over these instead of trusting a single split.
    Each member takes one of the best solutions found near `first` and assigns the orders a little random
    noise. Without delivery times (minutes all NaN) only movement, timing and ratings are used.
    Returns two versions of every member. `hidden`: each training order was assigned without its own delivery time, for when
    that order is predicted. `seen`: assigned with it, for when the order only helps to learn about its rider."""
    t, G, rows = _setup(d, minutes, base, ride)
    groups = [k for k in rows if not k.startswith("C")]
    out, seen = [[np.asarray(first).astype(object).copy() for _ in range(members)] for _ in range(2)]
    with get_context("spawn").Pool(workers, _init, (G,)) as pool:
        found = {k: [] for k in groups}
        start = [(k, rows[k], pd.factorize(first[rows[k]])[0]) for k in groups]
        jobs = [(k, i, lab.max() + 1, 0, lab) for k, i, lab in start]
        for turn in range(turns):
            for k, i, lab in start:
                if lab.max() > 0:
                    mixed = [_shuffle(lab, 7000 + 100 * turn + s) for s in range(8 if k.endswith("-1") else 1)]
                    jobs += [(k, i, m.max() + 1, 0, m) for m in mixed]
        jobs.sort(key=lambda j: -len(j[1]) * j[2])
        for k, s, b in pool.imap(_one, jobs):
            found[k].append((s, b))
        jobs = []
        for k in groups:
            q = sorted(found[k], key=lambda v: -v[0])
            q = [v for j, v in enumerate(q) if v[0] > q[0][0] - near and (j == 0 or v[0] < q[j - 1][0] - .5)]
            if past_only:
                jobs += [((k, rows[k], q[m % len(q)][1], noise, 100 + m), m) for m in range(members)]
                continue
            slot = np.arange(len(rows[k])) % 5
            jobs += [((k, rows[k], q[m % len(q)][1], slot, block, noise, 100 + m), m) for m in range(members) for block in range(-1, 5)]
        if past_only:
            for (k, i, whole, path), (_, m) in zip(pool.imap(_past, [j for j, _ in jobs]), jobs):
                out[m][i], seen[m][i] = [f"{k}_{x}" for x in path], [f"{k}_{x}" for x in whole]
            return [o.astype(str) for o in out], [o.astype(str) for o in seen]
        known = np.isfinite(minutes)
        for (k, i, block, path), (_, m) in zip(pool.imap(_final, [j for j, _ in jobs]), jobs):
            use = (~known[i]) if block < 0 else (known[i] & (np.arange(len(i)) % 5 == block))          # the same slots that were hidden
            names = np.array([f"{k}_{x}" for x in path], object)
            out[m][i[use]] = names[use]
            if block < 0:
                seen[m][i] = names
    for h, s in zip(out, seen):
        for k in groups:                # number riders by first appearance; the same rider keeps one name in both versions
            i = rows[k]
            code = {v: f"{k}_{j}" for j, v in enumerate(pd.unique(h[i]))}
            h[i], s[i] = [[code.setdefault(v, f"{k}_{len(code)}") for v in q[i]] for q in (h, s)]
    return [o.astype(str) for o in out], [o.astype(str) for o in seen]
