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
| City equation alone (fits in seconds) | 5.20 | |
| **Final: city equation + tree models** | **4.86** | |

## The idea: rebuild the city, then predict

Instead of adding more models, we asked how a delivery time is made in Navapur. We fitted a plain equation, mapped where it was wrong, named the cause, added it, and repeated. Each hidden rule below came out of that loop, using only the training data.

    minutes = ride(path, rider, vehicle, hour) x slow-day factor
            + reaching the restaurant from the rider's last drop
            + kitchen(restaurant, extra items, dinner rush, festival evening)
            + handover(partner, building)

## Key discoveries

1. **A river with three bridges.** Trips that cross one winding line run far too late, except near three points. Riders detour to a bridge, so the straight-line distance is wrong. This was the largest single gain (quick CatBoost check, one fold: 5.92 to 5.38).
2. **Slow buildings.** About 1 in 6 busy drop points adds a flat 6 to 7 minutes, whatever the vehicle, distance or partner.
3. **Slow days are on or off.** On 19 of 120 days every ride takes about 1.5 times longer, all day.
4. **Festival evenings.** On 6 days, 5 to 10 pm brings about 2.5 times the usual orders, and slow kitchens suffer most.
5. **Kitchens differ in three ways:** base time, extra time per item, and whether they slow down in the 6 to 10 pm rush.
6. **Riders can be recovered without IDs.** Orders go to riders who are already nearby (about 2.5 km from their last drop, against 7.5 km for a random order), and each rider's rating drifts in a 63-day wave. A beam search on both separates 133 riders with 100+ orders.
7. **Each rider has fast and slow hours,** up to about 15% apart.
8. **Eight erratic riders.** On about 30% of their orders the ride is about 5 times slower. Nothing in the data predicts which (AUC 0.53), so this sets a floor for everyone. For them we predict the average.
9. **Three partner systems were merged,** visible in the `order_time` format. Partner C logs UTC (+5:30 fixes it) and its deliveries take about 10 minutes longer at every distance.
10. **Restaurant coordinates are jittered by about 9 m.** Clustering recovers 408 real restaurants. Twelve vehicle and eleven payment spellings collapse to four each.

## What each feature is allowed to see

This follows the organisers' ruling of 22 December 2026.

* **Static characteristics** (river, buildings, kitchens, rider habits, similar trips) are learned from the whole training set. Training rows always get them out-of-fold, so no order sees its own delivery time.
* **Grouping** orders into restaurants, buildings and riders uses input columns only, never delivery times.
* **Time-dependent states** look back only. Whether today is slow is inferred from orders already *delivered* when the order is placed (right for 99.7% of orders). A festival evening is inferred from orders already *placed*. Rider position and workload use earlier orders only. Raw date columns are not given to the final models.
* Test delivery times are never available or used, and there is no external data and no hand labelling.

## Files

| File | What it does |
| --- | --- |
| `src/train_city.py` | Rebuilds the final submission |
| `src/city_equation.py` | The equation, the river search, slow-day and festival inference |
| `src/river_map_reference.json` | The river and bridges our final run found, to compare with your own `outputs/river_map.json` |
| `src/rider_tracker.py` | Recovers riders from movement and ratings |
| `src/navapur_features.py` | Cleaning, restaurants, drop points, workload, past-only and static features |
| `src/pipeline.py` | The earlier 21-model blend, kept for the record |

## Reproduce

```
pip install -r requirements.txt
# put train.csv and test.csv in data/
python src/train_city.py --data data --out outputs     # about 1 hour on 4 CPU cores
```

This writes `outputs/submission.csv`. Seeds are fixed. Validation is 5-fold shuffled KFold (seed 42); train and test cover the same dates. The river map is learned once from all training orders (about 30 numbers from 77,382 orders). Learning it without the held-out fold gives nearly the same map, and scored 5.18 on that fold.

`notebooks/navapur_eta.ipynb` walks through the earlier discoveries with charts. `offline/` contains a small tool that predicts one order typed in by hand, or a CSV, with no internet.
