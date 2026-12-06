"""Summarize the held-out fires using the two frozen networks."""
import argparse
import ast
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from train_numpy_baselines import encode, sigmoid

def predict(frame, file, coordinates, cutoff):
    with np.load(file) as saved:
        layer = encode(frame, coordinates, saved["mean"], saved["sd"])[0][:, 1:].astype("float32")
        for i in (0, 2, 4):
            layer = np.maximum(0, layer @ saved[f"arr_{i}"] + saved[f"arr_{i+1}"])
        return sigmoid(layer @ saved["arr_6"] + saved["arr_7"]) >= cutoff

def macro_f1(counts):
    tp, fp, fn, tn = counts.T
    return tp / (2*tp+fp+fn) + tn / (2*tn+fp+fn)

def summarize(database, frozen, output):
    source = Path(__file__).with_name("baseline.py").read_text(encoding="utf-8-sig")
    loader = next(node for node in ast.parse(source).body if getattr(node, "name", "") == "load_data")
    scope = dict(sqlite3=sqlite3, np=np, pd=pd)
    exec(compile(ast.Module(body=[loader], type_ignores=[]), "baseline.py", "exec"), scope)
    data, _ = scope["load_data"](database)
    t = data[data.FIRE_YEAR.between(2018,2020)].copy()
    t["month_id"] = t.date.dt.to_period("M")
    t["north"] = t.LATITUDE >= 37
    natural = t.target == 0
    blocks = []
    for model, coordinates, cutoff in [("calendar", False, .60), ("location", True, .70)]:
        prediction = predict(t, frozen / (model+".npz"), coordinates, cutoff)
        for label, mask in [("tp", natural & prediction), ("fp", ~natural & prediction),
                            ("fn", natural & ~prediction), ("tn", ~natural & ~prediction)]:
            t[model+"_"+label] = mask.astype(int)
        cols = [model+"_"+k for k in ("tp","fp","fn","tn")]
        blocks.append(t.groupby("month_id")[cols].sum().to_numpy())
    assert len(blocks[0]) == 36 and blocks[0].sum(0).tolist() == [977,3846,513,9912]
    assert blocks[1].sum(0).tolist() == [1180,1460,310,12298]
    cols = [m+"_"+k for m in ("calendar","location") for k in ("tp","fp","fn","tn")]
    output.mkdir(parents=True, exist_ok=True)
    monthly = t.groupby(["month_id","north"])[cols].sum()
    monthly.to_csv(output/"monthly_errors.csv")
    rows = []
    for boundary in (36,37,38):
        groups = t.groupby(t.LATITUDE.ge(boundary).rename("north"))[cols].sum().reset_index()
        groups["latitude_boundary"] = boundary
        rows.append(groups)
    regions = pd.concat(rows, ignore_index=True)
    regions.to_csv(output/"regional_errors.csv",index=False)
    draws = np.random.default_rng(42).integers(0,36,(10000,36))
    gain = macro_f1(blocks[1][draws].sum(1))-macro_f1(blocks[0][draws].sum(1))
    interval = np.quantile(gain,[.025,.975])
    pd.DataFrame([dict(months=36, replicates=len(gain),seed=42,lower=interval[0],upper=interval[1])]).to_csv(output/"month_bootstrap.csv",index=False)
    print(regions.to_string(index=False), interval, monthly.loc["2020-08"].to_string(), sep="\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("database","frozen","output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    summarize(args.database,args.frozen,args.output)
