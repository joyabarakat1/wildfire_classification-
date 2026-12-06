"""Plot the selected network's loss and its detections of recorded Natural fires."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from baseline import load_data
from test_errors import predict


def draw(database, results, output):
    output.mkdir(parents=True, exist_ok=True)
    curves = pd.read_csv(results / "learning_curves.csv")
    selected = curves[(curves.model == "8-4-2 relu") & (curves.features == "Calendar + location")]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(selected.epoch, selected.train_loss, label="Training")
    ax.plot(selected.epoch, selected.validation_loss, "--", label="Validation")
    best = selected.loc[selected.validation_loss.idxmin()]
    ax.scatter(best.epoch, best.validation_loss, color="black", zorder=3)
    ax.annotate(f"Epoch {int(best.epoch)}", (best.epoch, best.validation_loss),
                xytext=(0, 12), textcoords="offset points")
    ax.set(xlabel="Epoch", ylabel="Log loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "final_learning_curve.pdf")
    plt.close(fig)

    fires, _ = load_data(database)
    natural = fires[fires.FIRE_YEAR.between(2018, 2020) & fires.target.eq(0)]
    choices = pd.read_json(results / "frozen_choices.json")
    cutoff = choices.loc[choices.features.eq("Calendar + location"), "cutoff"].item()
    found = predict(natural, results / "frozen/location.npz", True, cutoff)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), sharex=True, sharey=True)
    for ax, mask, title in zip(axes, [found, ~found], ["Detected", "Missed"]):
        points = natural[mask]
        ax.scatter(points.LONGITUDE, points.LATITUDE, s=3, alpha=.6)
        ax.axhline(37, linestyle="--", color="grey", linewidth=.8)
        ax.set(title=f"{title} ({len(points):,})", xlabel="Longitude")
    axes[0].set_ylabel("Latitude")
    fig.tight_layout()
    fig.savefig(output / "test_natural_locations.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("database", "results", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    draw(args.database, args.results, args.output)
