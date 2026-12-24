# Beond · AIC 2026 · Navapur food delivery time prediction

**AI Confluence 2026 Hackathon, IIT Guwahati.** We predict how many minutes each food order in the fictional city of Navapur took to deliver. Scoring is RMSE in minutes.

| Model | 5-fold CV RMSE | Public RMSE |
| --- | --- | --- |
| Predict the average | 18.51 | |
| Starter notebook | about 17.9 | |
| LightGBM after cleaning (baseline) | 6.79 | |
| CatBoost + LightGBM blend, past-only features | 6.16 | 6.078 |
| + true restaurants and rider workload | 5.92 | 5.895 |
| 21-model blend with similar trips and recovered riders | 5.68 | |
| First city equation + tree models | 4.86 | 4.87 |
| Riders from input columns only (`--riders inputs`), one split | 4.55 | |
| **Same, averaged over ten plausible splits** | **4.50** | |
| **Riders sharpened with only the training delivery times known when each order was placed** (`--riders past`), ten splits | **4.449** | **4.466** |
| Riders sharpened with training delivery times, one split | 4.46 | |
| Same, averaged over ten plausible splits | 4.42 | |

## The idea: rebuild the city, then predict

Instead of adding more models, we asked how a delivery time is made in Navapur. We fitted a plain equation, mapped where it was wrong, named the cause, added it, and repeated. Each hidden rule below came out of that loop, using only the training data.

    minutes = ride(path, rider, vehicle, time of day, shift) x slow-day factor
            + the longer of: kitchen(restaurant, items, rush hour), rider reaching the restaurant
            + handover(partner, building, market area, payment, festival)

## Key discoveries

1. **A river with three bridges.** Trips that cross one winding line run far too late, except near three points. Riders detour to a bridge, so the straight-line distance is wrong. This was the largest single gain.
2. **Riders can be recovered without IDs.** Orders go to riders who are already nearby (typically 2.6 km from their last drop, against 8.7 km for a random order), each rating drifts in a 63-day wave, and each rider has their own speed. A beam search separates 144 riders. For some orders it stays unclear who took them, so we average predictions over ten plausible splits.
3. **Riders work six-hour shifts,** starting at 7, 9, 11, 16, 18 or 22. Inside the shift a ride takes about 16% less time than outside it, and a rider's first order of the day takes about 3 minutes longer.
4. **The kitchen cooks while the rider travels.** The wait is the longer of the two, not their sum. Kitchens slow down from 12:00 to 14:30 and from 19:00 to 22:00, and every extra item adds about 6% to the kitchen's time.
5. **Three evening markets,** about 1 km in radius. From 18:00 to 21:30 on weekdays and 17:00 to 22:00 on weekends, a pickup inside takes 6.8 minutes longer and a drop 6.7.
6. **Slow buildings.** 74 of the 400 drop points with 40 or more orders add 8.2 minutes. The others add nothing.
7. **Slow days are on or off.** On 19 of 120 days every ride takes 1.52 times as long, all day.
8. **Festival evenings.** On 6 days, 5 to 10 pm brings 2.3 times the usual orders and every delivery is later.
9. **Eight erratic riders.** On about a third of their orders the ride is about 5 times slower. We found nothing that predicts which, so this sets a floor. For them we predict the average.
10. **Three partner systems were merged,** visible in the `order_time` format. Partner C logs UTC (+5:30 fixes it) and at the same distance its deliveries take about 13 minutes longer than partner A's and 11 longer than B's.
11. **Restaurant coordinates are jittered by about 10 m.** Clustering recovers 408 real restaurants. Twelve vehicle and eleven payment spellings collapse to four each.

## What each feature is allowed to see

This follows the organisers' ruling of 22 December 2026.

* **Static characteristics** (river, buildings, kitchens, rider habits, similar trips) are learned from the whole training set. Training rows always get them out-of-fold, so no order sees its own delivery time.
* **Grouping** orders into restaurants and buildings uses input columns only. With `--riders inputs` the rider split also uses input columns only. The default setting sharpens it with the delivery times of *training* orders, because each rider's speed is a lasting trait; in cross-validation this is redone in every fold without the held-out orders. One limit of that default: a delivery that finishes later the same day can change which rider an earlier order is given to (4% of training orders). `--riders past` removes this. There, an order's rider depends only on delivery times already known when it was placed, and the whole training set is used only for lasting traits such as each rider's speed. `tests/check_past_only.py` checks it.
* **Time-dependent states** look back only. Whether today is slow is inferred from orders already *delivered* when the order is placed. A festival is inferred from orders already *placed* and *delivered*. Rider position and workload use earlier orders only. Raw date columns are not given to the final models. Noisy orders and erratic riders count less while the trees learn.
* Test delivery times are never available or used, and there is no external data and no hand labelling.

## Files

| File | What it does |
| --- | --- |
| `src/train_city.py` | Rebuilds the final submission |
| `src/city_equation.py` | The equation, the river search, slow-day and festival inference |
| `src/river_map_reference.json` | The river and bridges that `find_river` learned from the training orders. `train_city.py` starts from it; `--new-map` learns it again |
| `src/rider_tracker.py` | First rider split, from movement and ratings |
| `src/rider_speed.py` | Sharpens the rider split with each rider's speed and shift |
| `src/navapur_features.py` | Cleaning, restaurants, drop points, workload, past-only and static features |
| `tests/check_past_only.py` | Self-check that later delivery times never change an earlier order under `--riders past` |
| `src/pipeline.py` | The earlier 21-model blend, kept for the record |

## Reproduce

```
pip install -r requirements.txt        # requirements-exact.txt has the versions we used
# put train.csv and test.csv in data/
python src/train_city.py --data data --out outputs --riders inputs     # riders from input columns only, about 1.5 hours on 4 CPU cores
python src/train_city.py --data data --out outputs_speed               # riders also from training delivery times, about 2.5 hours
python src/train_city.py --data data --out outputs_past --riders past   # the same, but only delivery times known when each order was placed, about 3 hours
```

This writes `outputs/submission.csv`. Seeds are fixed. Validation is 5-fold shuffled KFold (seed 42); train and test cover the same dates. The river map is learned once from all training orders (55 numbers from 77,382 orders: 49 river points and 3 bridges). With an earlier version of the equation, learning it without the held-out fold gave nearly the same map and score.

**What to expect from a rebuild.** Processors round the last digits differently, and small differences grow in the river search and in the tree models. So the first two commands give a close score on another computer, but not an identical file. On a second computer, the version from input columns scored 4.496 with the saved map and 4.506 with `--new-map`, against 4.501 originally. The default version scored 4.432 with `--new-map`, against 4.417. `--riders past` limits the arithmetic to basic processor instructions to reduce this. Two full builds on one computer gave identical files; we have not tested it on a second computer.

`notebooks/navapur_eta.ipynb` walks through the cleaning, the hidden rules of the city and the validation, with charts. `offline/` contains a small tool that predicts one order typed in by hand, or a CSV, with no internet.

## Acknowledgements
The analysis and code were written with the help of Claude (Anthropic), an AI assistant. Libraries: NumPy, pandas, SciPy, scikit-learn, LightGBM, CatBoost, Matplotlib. The only data used is the data provided by the organisers.
