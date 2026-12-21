# Navapur delivery-time predictor (offline)

Predicts food-delivery minutes for Navapur orders with our final model: 79% CatBoost + 22% LightGBM, cross-validated RMSE 6.16 minutes. Runs fully offline. No AI, internet or account is needed.

## One-time setup (Windows)

1. Install Python 3.11 or newer from python.org. Tick "Add python.exe to PATH" during install.
2. Open this folder, click the address bar, type `cmd` and press Enter.
3. Run: `pip install -r requirements.txt`

## Predict

- **One order by hand:** double-click `predict_one_order.bat`. Type each detail, or press Enter to keep the example. It prints the predicted minutes.
- **Many orders from a CSV:** double-click `predict_csv.bat` and drag the CSV into the window. The CSV needs the same columns as `test.csv`. It writes `<name>_predictions.csv` next to it.
- Command line: `python predict.py --csv test.csv`

`order_time` decides the partner system: `2027-01-21 08:17:26` is partner A, `21-01-2027 08:17` is partner B, and `2027-01-21T02:47:26Z` is partner C (UTC). Vehicle and payment accept any spelling from the data, such as Bike, motorcycle or MOTORCYCLE.

## Rebuild the models from scratch

`python train.py --data <folder with train.csv>` takes about 5 to 10 minutes on a 4-core laptop. It writes `models/`.

## Files

| File | What it is |
| --- | --- |
| `navapur_features.py` | Cleaning and features, shared by training and prediction |
| `train.py` | Trains and saves both models |
| `predict.py` | Loads the saved models and predicts |
| `models/` | `cat.cbm`, `lgb.txt`, `meta.json` (blend weights) and `history.csv.gz` (past orders used for past-only features) |

## Rule compliance

Time-dependent features for an order use only training orders that were placed and delivered before that order was placed, as the organisers ruled on 21 Dec 2026.
