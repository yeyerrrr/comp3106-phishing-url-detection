"""Reads the PhiUSIIL CSV, computes our features for every URL and saves them.

Usage:
    python extract_features.py [path/to/PhiUSIIL_Phishing_URL_Dataset.csv]
"""

import csv
import os
import statistics
import sys

from src.data import load_raw_urls
from src.features import FEATURE_NAMES, base_domain, extract_features, get_host

RAW_PATH = os.path.join("data", "PhiUSIIL_Phishing_URL_Dataset.csv")
OUT_PATH = os.path.join("data", "features.csv")
SUMMARY_PATH = os.path.join("results", "feature_summary.csv")


def main():
    raw_path = sys.argv[1] if len(sys.argv) > 1 else RAW_PATH
    urls, labels = load_raw_urls(raw_path)
    print(f"Loaded {len(urls)} URLs ({sum(labels)} phishing, {len(labels) - sum(labels)} legitimate)")

    rows = [extract_features(url) for url in urls]

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["url", "domain"] + FEATURE_NAMES + ["is_phishing"])
        for url, features, label in zip(urls, rows, labels):
            writer.writerow([url, base_domain(get_host(url))] + features + [label])
    print(f"Saved features to {OUT_PATH}")

    # compare the average of each feature for the two classes
    os.makedirs("results", exist_ok=True)
    with open(SUMMARY_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["feature", "mean_legitimate", "mean_phishing"])
        print(f"\n{'feature':<22}{'legit':>10}{'phishing':>10}")
        for j, name in enumerate(FEATURE_NAMES):
            legit = statistics.mean(row[j] for row, y in zip(rows, labels) if y == 0)
            phish = statistics.mean(row[j] for row, y in zip(rows, labels) if y == 1)
            writer.writerow([name, round(legit, 3), round(phish, 3)])
            print(f"{name:<22}{legit:>10.3f}{phish:>10.3f}")
    print(f"\nSaved class comparison to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
