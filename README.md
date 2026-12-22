# Beond · AIC 2026 · Navapur food delivery time prediction

**AI Confluence 2026 Hackathon, IIT Guwahati.** We predict how many minutes each food order in the fictional city of Navapur took to deliver. Scoring is RMSE in minutes.

| Model | 5-fold CV RMSE | Public RMSE |
| --- | --- | --- |
| Predict the average | 18.51 | |
| Starter notebook | about 17.9 | |
| LightGBM after cleaning (baseline) | 6.79 | |
| CatBoost + LightGBM blend, rule-compliant | 6.16 | 6.078 |
| 3 CatBoost + 3-seed LightGBM blend | 6.09 | |
| + true restaurants and rider workload | 5.92 | 5.895 |
| + similar-route history, route geometry, drop points | 5.76 | |
| + second-stage correction model | 5.73 | |
| + CatBoost on raw minutes (2 seeds) | 5.71 | |
| + real riders (98, not 300) | 5.69 | |
| **Final: + per-rider correction in the second stage** | **5.68** | |

## Key discoveries

1. **The data is merged from three partner systems.** You can tell them apart by the `order_time` format: A `2026-11-04 00:18:25` (37,200 train rows), B `22-11-2026 08:45` (31,648) and C `2026-11-04T00:18:25Z` (8,534).
2. **Partner C logs time in UTC.** Its order hours peak at 2 pm until shifted by +5:30, after which it matches A and B.
3. **Partner C deliveries take about 10 minutes longer at every distance.** It looks like C starts or stops the clock differently (intercept 33.8 vs about 23 minutes; similar minutes per km).
4. **Twelve vehicle spellings and eleven payment spellings** collapse to 4 vehicles and 4 payment methods.
5. **Partners differ in precision.** B rounds ratings to 0.5 and misses rider age 25% of the time; C uses 2-decimal ratings and order values.
6. **Riders and restaurants can be recognised without IDs.** Partner + vehicle + age + rating identifies about 300 riders, and rounded coordinates give about 840 restaurant locations. Rider speed is the strongest learned effect.
7. **Restaurant coordinates are jittered by about 9 m.** DBSCAN recovers 408 real restaurants (88% single-cuisine); simple rounding had split them.
8. **Rider workload matters.** Orders the same rider took in the last 15 to 60 minutes, and the restaurant's recent queue, cut CatBoost error from 6.19 to 6.03.
9. **Slow days.** About 20 of 120 days run 5+ minutes slower, with 24% more orders, hitting bicycles and EVs hardest. These are probably rain or event days.
10. **Routes have memory.** How late the most similar trips in the training data ran (nearby restaurant and nearby drop point), and whether the route crosses the 3 km city core, cut CatBoost error from 6.03 to 5.95. Customer drop points cluster into about 2,300 places, used as an ID.
11. **A rider's rating jitters from order to order** (about ±0.06; partner C shows it at 2 decimals). So partner + vehicle + age + exact rating split each real rider into several IDs. Grouping close ratings within partner, vehicle and age finds 98 real riders. Their history cut CatBoost error from 5.95 to 5.91.

## Method

* **Cleaning:** detect the partner, convert C to IST, normalise labels, haversine and Manhattan distance, bearing, rotated coordinates, time of day, weekday and day of season.
* **Rule-compliant history features:** rider speed, restaurant speed and "how slow is today so far" are smoothed averages of residual minutes, using only training orders that were placed *and delivered* before the order being predicted (`src/navapur_features.py`, `past_encoding`). This follows the organisers' ruling of 21 Dec 2026 on time-dependent features.
* **Route features:** for each order, the mean residual minutes of its 11 and 51 nearest training trips in (restaurant, drop) coordinates. Training rows get this out-of-fold (inner 5-fold), so no row sees its own label. Geometry: trip midpoint, distance of each end and of the route from the city centre, km driven inside the 3 km core.
* **Models:** CatBoost (depth 8, rider, restaurant and drop point as categorical IDs) on log(minutes), and LightGBM (15 leaves) on log or raw minutes.
* **Validation:** 5-fold shuffled KFold (seed 42). Train and test cover the same dates. A shuffled-label check scores 18.51, so there is no leakage.
* **Blend:** non-negative least squares on out-of-fold predictions, weights in `outputs/blend.json`.
* **Second stage:** a small LightGBM learns what the blend still gets wrong, from the order's features plus the blend's prediction, trained on out-of-fold predictions only. It mainly fixes long bicycle trips (bicycle error 8.36 to 8.18).

## Reproduce

```
pip install -r requirements.txt
# put train.csv and test.csv in data/
python src/pipeline.py --data data --out outputs     # about 9 hours on 4 CPU cores
```
This writes `outputs/submission.csv`. Use `--only cat_d8_s42` to train a single model as a quick check.

`notebooks/navapur_eta.ipynb` (also on Colab) walks through every discovery with charts.

`offline/` contains a small tool that predicts one order typed in by hand, or a CSV, from saved models with no internet.
