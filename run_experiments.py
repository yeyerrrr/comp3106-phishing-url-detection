"""Runs all the experiments and saves the results in results/.

1. Random 80/20 split. The tree depth is tuned with 5-fold CV on the 80%,
   and all models are compared with 5-fold CV, then tested once on the 20%.
2. Unseen-domain split: no domain is in both train and test.
3. Same random split, but is_https and num_special are set to the same value
   for every URL, to see how much the models depend on them.

Usage:
    python run_experiments.py
"""

import csv
import os

from src.data import domain_split, k_folds, load_features, take, train_test_split
from src.evaluate import average_metrics, metrics, print_confusion, time_per_url
from src.features import FEATURE_NAMES
from src.fuzzy import FuzzyClassifier
from src.naive_bayes import NaiveBayes
from src.tree import DecisionTree, tune_depth

FEATURES_PATH = os.path.join("data", "features.csv")
RESULTS_DIR = "results"
DEPTHS = range(2, 31)
TIMING_SAMPLE = 2000
MAX_MISTAKES_SAVED = 200


def make_models(depth):
    return {
        "Naive Bayes": lambda: NaiveBayes(),
        "Naive Bayes (binned)": lambda: NaiveBayes(binned=True),
        "Fuzzy (Godel)": lambda: FuzzyClassifier("godel"),
        "Fuzzy (Goguen)": lambda: FuzzyClassifier("goguen"),
        "Decision tree": lambda: DecisionTree(depth),
    }


def predict_all(model, X):
    if hasattr(model, "predict_many"):
        return model.predict_many(X)
    return [model.predict(x) for x in X]


def cross_validate(X, y, train_indices, depth):
    results = {}
    for name, make in make_models(depth).items():
        fold_results = []
        for fold_train, fold_val in k_folds(train_indices):
            model = make().fit(take(X, fold_train), take(y, fold_train))
            fold_results.append(metrics(take(y, fold_val), predict_all(model, take(X, fold_val))))
        results[name] = average_metrics(fold_results)
        print(f"  {name:<16} " + "  ".join(f"{k} {v:.4f}" for k, v in results[name].items()))
    return results


def evaluate_split(split_name, urls, X, y, train, test, depth, save_mistakes=False):
    print(f"\n=== {split_name}: {len(train)} train, {len(test)} test ===")
    X_train, y_train = take(X, train), take(y, train)
    X_test, y_test = take(X, test), take(y, test)
    rows = []
    for name, make in make_models(depth).items():
        model = make().fit(X_train, y_train)
        predictions = predict_all(model, X_test)
        result = metrics(y_test, predictions)
        ms = time_per_url(model.predict, X_test[:TIMING_SAMPLE])
        print()
        print_confusion(y_test, predictions, f"{name}  (recall {result['recall']:.4f}, "
                                             f"F1 {result['f1']:.4f}, {ms:.4f} ms/URL)")
        rows.append([split_name, name] + [round(result[k], 4) for k in
                    ("accuracy", "precision", "recall", "f1")] +
                    [result["tp"], result["fp"], result["fn"], result["tn"], round(ms, 4)])
        if save_mistakes:
            save_wrong_urls(name, model, take(urls, test), X_test, y_test, predictions)
    return rows


def save_wrong_urls(model_name, model, urls, X, y, predictions):
    filename = "mistakes_" + model_name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".csv"
    with open(os.path.join(RESULTS_DIR, filename), "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["url", "actual", "predicted", "reason"])
        saved = 0
        for url, x, actual, predicted in zip(urls, X, y, predictions):
            if actual != predicted and saved < MAX_MISTAKES_SAVED:
                label = {0: "legitimate", 1: "phishing"}
                writer.writerow([url, label[actual], label[predicted], model.reason(x)])
                saved += 1


def without_https_and_special(X):
    https = FEATURE_NAMES.index("is_https")
    special = FEATURE_NAMES.index("num_special")
    new_X = []
    for row in X:
        row = list(row)
        row[https] = 1
        row[special] = 0
        new_X.append(row)
    return new_X


def write_csv(filename, header, rows):
    with open(os.path.join(RESULTS_DIR, filename), "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    urls, domains, X, y = load_features(FEATURES_PATH)
    print(f"Loaded {len(y)} URLs ({sum(y)} phishing)")

    train, test = train_test_split(y)

    print("\nTuning decision tree depth with 5-fold CV...")
    depth, depth_scores = tune_depth(X, y, train, DEPTHS)
    for d, score in depth_scores.items():
        print(f"  depth {d:>2}: F1 {score:.4f}")
    print(f"Best depth: {depth}")
    write_csv("tree_depth.csv", ["depth", "cv_f1"], [[d, round(s, 4)] for d, s in depth_scores.items()])

    print("\n5-fold cross-validation on the training set:")
    cv = cross_validate(X, y, train, depth)
    write_csv("cv_results.csv", ["model", "accuracy", "precision", "recall", "f1"],
              [[name] + [round(r[k], 4) for k in ("accuracy", "precision", "recall", "f1")]
               for name, r in cv.items()])

    rows = evaluate_split("Random split", urls, X, y, train, test, depth, save_mistakes=True)

    domain_train, domain_test = domain_split(domains)
    shared = set(take(domains, domain_train)) & set(take(domains, domain_test))
    print(f"\nDomains shared between train and test in the domain split: {len(shared)}")
    rows += evaluate_split("Unseen domains", urls, X, y, domain_train, domain_test, depth)

    rows += evaluate_split("Random split, no is_https/num_special", urls,
                           without_https_and_special(X), y, train, test, depth)

    write_csv("results.csv", ["split", "model", "accuracy", "precision", "recall", "f1",
                              "tp", "fp", "fn", "tn", "ms_per_url"], rows)

    tree = DecisionTree(depth).fit(take(X, train), take(y, train))
    with open(os.path.join(RESULTS_DIR, "tree_rules.txt"), "w", encoding="utf-8") as file:
        file.write(f"Decision tree, max depth {depth} (first 4 levels shown)\n\n")
        file.write(tree.rules_text())

    print(f"\nSaved everything to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
