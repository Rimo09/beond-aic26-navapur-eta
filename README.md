# Navapur food delivery time

**Team Beond, AI Confluence 2026, IIT Guwahati.** An order comes in. How many minutes will the delivery take? We answer that for 33,061 orders, after learning from 77,382 orders where the time is known.

| | Error in minutes (RMSE) |
| --- | --- |
| Always guess the average | 18.51 |
| First model after cleaning the data | 6.79 |
| The real restaurants found | 5.92 |
| River and first city equation | 4.86 |
| **Final model, our own test** | **4.449** |
| **Final model, public board** | **4.466** |

Our own test is 5-fold cross-validation: every order is predicted by a model that has not seen it.

## How it works

We worked out how a delivery time is made in Navapur and wrote it as an equation:

    minutes = ride (path, rider, vehicle, time of day, shift, slow day)
            + wait (the longer of: the kitchen, the rider reaching the restaurant)
            + handover (company, building, market, payment, festival)

We fitted it, looked at where it was wrong, found the reason, added it, and repeated. The equation alone scores 4.562. Four tree models (two CatBoost, two LightGBM) then learn what it still misses, and a weighted average of the four gives 4.449. Noisy orders and erratic riders count less in training.

## What we found

Everything comes from the data we were given. We used no outside map or weather.

1. **A river with three bridges.** Trips that cross one winding line are far too late, except near three points. Under 1 km, a trip takes 26.3 minutes on the same side and 51.3 across.
2. **144 riders without their IDs.** The next pickup is usually close to the last drop (2.6 km, against 8.7 km for random orders), each rating moves in a 63-day wave, and each rider has their own speed. Where it is unclear who rode, we average ten likely answers.
3. **Shifts of about six hours.** Inside a shift a ride takes about 16% less time than outside it. The first order takes about 3 minutes longer.
4. **The kitchen cooks while the rider travels.** So the wait is the longer of the two, not the sum. Kitchens are about 16% slower from 12:00 to 14:30 and from 19:00 to 22:00. Each extra item adds about 6%.
5. **Three evening markets**, about 1 km in radius. A pickup there takes 6.8 minutes more, a drop 6.7.
6. **Slow buildings.** 74 of the 400 drop points with 40 or more orders add 8.2 minutes. The others add nothing.
7. **19 slow days out of 120.** Every ride takes 1.52 times as long, all day.
8. **Six festival evenings** with 2.3 times the usual orders and later deliveries.
9. **Three companies in one file**, visible in how they write the time. Company C writes UTC, so we add 5:30. At the same distance it takes about 13 minutes longer than A and 11 longer than B.
10. **408 real restaurants.** Their locations are shifted by about 10 m, so one restaurant looks like hundreds until you group the points.
11. **Eight erratic riders.** About a third of their rides are several times slower, and nothing we tested predicts which. They have 6.4% of the orders and make 32.2% of our squared error.

## How we follow the rules

* **Things that last** (river, buildings, kitchens, a rider's speed) are learned from all training orders. A training order never sees its own delivery time.
* **Anything about today** only looks back. A slow day is judged from orders already delivered, a festival from orders already placed or delivered.
* **Riders** are worked out from the input columns and from training delivery times already known when the order was placed. The organisers allowed training delivery times on 23 December 2026.
* **Restaurants and buildings** are grouped from input columns only.
* We use no test delivery times, no outside data and no hand labelling.
* **Leak check:** we replaced 15,477 held-out delivery times with random numbers and built the inputs again. None of the 92 inputs changed. This covered one of the five parts, with the river map kept fixed.

## How to run it

Put `train.csv` and `test.csv` in `data/`, then:

```
pip install -r requirements.txt
python src/train_city.py --data data --out outputs --riders past
```

This takes about 3 hours on 4 CPU cores and writes `outputs/submission.csv`, our file v9. No GPU is needed. `requirements-exact.txt` lists the exact library versions we used.

Two full builds on one computer gave identical files. On another computer the score should be close, but the file can differ slightly, because processors round differently. The build starts from our saved river map (55 numbers, learned from the training orders). Add `--new-map` to learn it again.

Our second file is v5, with a score of 4.465 in our own test and 4.468 on the public board. To rebuild it: `git checkout 678224f`, copy `src/river_map_reference.json` to `outputs_v5/river_map.json`, and run `python src/train_city.py --data data --out outputs_v5`. In v5, a delivery that finishes later the same day can change the rider of an earlier order (3% to 4% of orders). v9 removes this.

## What is in this repository

| File | What it does |
| --- | --- |
| `src/train_city.py` | Runs everything and writes the final file |
| `src/city_equation.py` | The equation, the river search, slow days and festivals |
| `src/rider_tracker.py`, `src/rider_speed.py` | Work out who rode each order |
| `src/navapur_features.py` | Cleaning, restaurants, buildings and the other inputs |
| `src/river_map_reference.json` | The saved river and bridges |
| `tests/check_past_only.py` | Checks that later delivery times never change an earlier order's rider |
| `notebooks/navapur_eta.ipynb` | The discoveries, with charts |
| `src/pipeline.py`, `offline/` | Older versions, not used for the final file |

## Acknowledgement

The analysis and code were written with the help of Claude (Anthropic), an AI assistant. Libraries: NumPy, pandas, SciPy, scikit-learn, LightGBM, CatBoost, Matplotlib.
