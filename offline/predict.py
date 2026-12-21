"""Predict delivery minutes with the saved model. No internet or AI needed.

  python predict.py --csv orders.csv            -> writes orders_predictions.csv
  python predict.py                             -> type one order's details
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
import catboost as cb, lightgbm as lgb
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from navapur_features import clean, features_cat, features_lgb

HERE = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(HERE, "models")
COLS = ["order_time", "restaurant_lat", "restaurant_lon", "cuisine", "restaurant_rating", "drop_lat",
        "drop_lon", "items_count", "order_value", "payment_method", "rider_age", "rider_vehicle", "rider_rating"]


def load():
    meta = json.load(open(os.path.join(MD, "meta.json")))
    cat = cb.CatBoostRegressor(); cat.load_model(os.path.join(MD, "cat.cbm"))
    lg = lgb.Booster(model_file=os.path.join(MD, "lgb.txt"))
    hist = pd.read_csv(os.path.join(MD, "history.csv.gz"))
    return meta, cat, lg, hist


def predict(df, meta, cat, lg, hist):
    q = clean(df)
    pc = np.exp(cat.predict(features_cat(q, hist)[meta["cat_features"]]))
    pl = np.exp(lg.predict(features_lgb(q, hist)[meta["lgb_features"]]))
    p = meta["w_cat"] * pc + meta["w_lgb"] * pl
    return np.clip(p, *meta["clip"]), pc, pl


def ask():
    print("Enter the order details (press Enter to accept the example in brackets).")
    ex = {"order_time": "2027-01-21 08:17:26", "restaurant_lat": "16.429119", "restaurant_lon": "75.035764",
          "cuisine": "Biryani", "restaurant_rating": "4.6", "drop_lat": "16.435404", "drop_lon": "75.046619",
          "items_count": "3", "order_value": "618", "payment_method": "UPI", "rider_age": "18",
          "rider_vehicle": "scooter", "rider_rating": "4.9"}
    row = {}
    for c in COLS:
        v = input(f"  {c} [{ex[c]}]: ").strip() or ex[c]
        row[c] = v
    d = pd.DataFrame([row])
    for c in COLS:
        if c not in ("order_time", "cuisine", "payment_method", "rider_vehicle"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--out")
    a = ap.parse_args()
    meta, cat, lg, hist = load()
    if a.csv:
        df = pd.read_csv(a.csv)
        p, _, _ = predict(df, meta, cat, lg, hist)
        out = a.out or os.path.splitext(a.csv)[0] + "_predictions.csv"
        res = pd.DataFrame({"id": df["id"] if "id" in df else np.arange(len(df)), "delivery_minutes": np.round(p, 3)})
        res.to_csv(out, index=False)
        print(f"Wrote {len(res)} predictions to {out}")
    else:
        while True:
            d = ask()
            p, pc, pl = predict(d, meta, cat, lg, hist)
            q = clean(d)
            print(f"\n  Predicted delivery time: {p[0]:.1f} minutes")
            print(f"  (CatBoost {pc[0]:.1f}, LightGBM {pl[0]:.1f}; distance {q.dist_km.iloc[0]:.2f} km, "
                  f"partner {q.partner.iloc[0]}, vehicle {q.veh.iloc[0]})\n")
            if input("Predict another? (y/n): ").strip().lower() != "y":
                break
