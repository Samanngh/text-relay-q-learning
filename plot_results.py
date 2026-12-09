"""Plot success rates and seed ranges from a benchmark CSV."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    with args.metrics.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["wording"], row["agent"], int(row["training_steps"])
            groups[key].append(float(row["success_rate"]))

    figure, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    styles = {
        "Tabular Q": ("#985822", "o"),
        "Linear Q": ("#176c65", "s"),
        "DQN": ("#3d4d9b", "^"),
    }
    panels = (("familiar", "Familiar wording"), ("paraphrased", "Held-out paraphrases"))
    for axis, (condition, title) in zip(axes, panels, strict=True):
        random_rates = [value for (wording, name, _), values in groups.items()
                        if wording == condition and name == "Random" for value in values]
        if random_rates:
            axis.axhline(np.mean(random_rates), color="#626873", linestyle=":", label="Random")
        for name, (color, marker) in styles.items():
            steps = sorted(step for wording, model, step in groups
                           if wording == condition and model == name)
            series = [groups[condition, name, step] for step in steps]
            axis.fill_between(steps, [min(x) for x in series], [max(x) for x in series],
                              color=color, alpha=0.12, linewidth=0)
            axis.plot(steps, [np.mean(x) for x in series], label=name, color=color,
                      marker=marker, markersize=4)
        axis.set(title=title, xlabel="Training interactions", ylim=(-0.02, 1.05))
        axis.grid(axis="y", alpha=0.2)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    axes[0].set_ylabel("Episodes completed")
    axes[0].legend(loc="lower right", frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
