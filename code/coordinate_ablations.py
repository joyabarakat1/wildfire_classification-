"""Refit the weighted logistic coordinate ablations on training and validation fires."""
import argparse
from pathlib import Path
import pandas as pd
from baseline import load_data
from train_numpy_baselines import encode, fit, metrics, sigmoid

def run(database, output):
    data, _ = load_data(database)
    train = data[data.FIRE_YEAR <= 2014]
    val = data[data.FIRE_YEAR.between(2015, 2017)]
    x, means, scales, names = encode(train, True)
    v = encode(val, True, means, scales)[0]
    calendar = names[:-2]
    lat, lon = names[-2:]
    groups = {"Calendar only": calendar, "Calendar + latitude": calendar+[lat],
              "Calendar + longitude": calendar+[lon], "Coordinates only": ["intercept",lat,lon],
              "Calendar + both": names}
    rows = []
    for label, features in groups.items():
        columns = [names.index(feature) for feature in features]
        weights, _ = fit(x[:, columns], train.target.to_numpy(),
                         v[:, columns], val.target.to_numpy(), balanced=True)
        human = sigmoid(v[:, columns] @ weights) >= 0.50
        score = metrics(val.target.to_numpy(), human)["macro_f1"]
        rows.append({"inputs": label, "validation_macro_f1": score})
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.database, args.output)
