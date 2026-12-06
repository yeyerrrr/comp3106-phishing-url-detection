"""Makes the graphs for the report from the files saved by run_experiments.py.

Usage:
    python make_graphs.py
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
MODELS = ["Naive Bayes", "Naive Bayes (binned)", "Fuzzy (Godel)", "Fuzzy (Goguen)", "Decision tree"]
COLOURS = ["#257de0", "#ee7fac", "#f47230", "#00b894", "#f2a600"]
HATCHES = ["", "xx", "//", "\\\\", ".."]


def read_csv(filename):
    with open(os.path.join(RESULTS_DIR, filename), newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def bar_chart(rows, metric, title, filename):
    splits = list(dict.fromkeys(row["split"] for row in rows))
    width = 0.16
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, model in enumerate(MODELS):
        values = [float(row[metric]) for split in splits for row in rows
                  if row["split"] == split and row["model"] == model]
        positions = [s + (i - 2) * width for s in range(len(splits))]
        bars = ax.bar(positions, values, width * 0.9, label=model, color=COLOURS[i],
                      hatch=HATCHES[i], edgecolor="white")
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5, padding=2)
    ax.set_xticks(range(len(splits)))
    ax.set_xticklabels([split.replace(", ", ",\n") for split in splits])
    ax.set_ylabel(metric.capitalize())
    ax.set_ylim(0, 1.08)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5, fontsize=8, frameon=False)
    ax.grid(axis="y", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, filename), dpi=200)
    plt.close(fig)


def depth_chart(rows, filename):
    depths = [int(row["depth"]) for row in rows]
    scores = [float(row["cv_f1"]) for row in rows]
    best = depths[scores.index(max(scores))]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(depths, scores, marker="o", markersize=5, linewidth=2, color=COLOURS[0])
    ax.axvline(best, color="#666666", linestyle="--", linewidth=1)
    ax.annotate(f"best depth = {best}", (best, max(scores)), textcoords="offset points",
                xytext=(6, -14), fontsize=8, color="#444444")
    ax.set_xlabel("Max depth")
    ax.set_ylabel("Mean F1 (5-fold CV)")
    ax.set_title("Decision tree: depth vs cross-validation F1")
    ax.grid(color="#dddddd", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, filename), dpi=200)
    plt.close(fig)


def main():
    results = read_csv("results.csv")
    bar_chart(results, "recall", "Phishing recall on each test set", "recall.png")
    bar_chart(results, "f1", "F1 score on each test set", "f1.png")
    depth_chart(read_csv("tree_depth.csv"), "tree_depth.png")
    print(f"Saved recall.png, f1.png and tree_depth.png to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
