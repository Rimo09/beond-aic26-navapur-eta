"""Self-check of `--riders past`: with a rider's lasting traits fixed, minutes that became known after a moment must not
change how any earlier order is grouped. Usage: python tests/check_past_only.py data outputs"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import rider_speed as rs, train_city as T

d, n = T.load(sys.argv[1], sys.argv[2])
y = np.full(len(d), np.nan)
y[:n] = d.delivery_minutes.values[:n]
base, ride = np.full(len(d), 15.), 4. * d.dist_km.values          # a rough equation is enough here
t, G, rows = rs._setup(d, y, base, ride)
rs._init(G)
rng = np.random.default_rng(0)
for k in ("B_scooter_-1", "A_scooter_25"):
    if k not in rows:
        k = next(q for q in rows if q.startswith("A"))
    i = rows[k]
    b = rs._one((k, i, 8 if k.endswith("-1") else 2, 0, None))[2]
    path = rs._past((k, i, b, .3, 1))[3]
    known = changed = 0
    for T0 in (30 * 1440 + 13 * 60, 60 * 1440 + 19 * 60):
        G["y"] = y.copy()
        late = np.isfinite(y) & (t + y >= T0)
        G["y"][late] = np.maximum(T0 - t[late], 0) + rng.uniform(1, 200, late.sum())        # nonsense, still later than T0
        rs._init(G)
        new = rs._past((k, i, b, .3, 1))[3]
        before = t[i] < T0 + 60          # orders of the hour that begins at T0 may use what was known at T0
        assert (new[before] == path[before]).all(), (k, T0)
        known, changed = known + before.sum(), changed + (new[~before] != path[~before]).sum()
    print(k, "orders", len(i), "| earlier orders unchanged:", known, "| later orders that changed:", changed)
    G["y"] = y
    rs._init(G)
