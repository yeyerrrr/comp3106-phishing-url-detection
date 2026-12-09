"""Demo: type a URL and see what each model thinks and why.

The models are trained on the same 80% training split used in run_experiments.py.

Usage:
    python demo.py
"""

import csv
import os

from src.data import load_features, take, train_test_split
from src.features import FEATURE_NAMES, extract_features
from src.fuzzy import FuzzyClassifier
from src.naive_bayes import NaiveBayes
from src.tree import DecisionTree

FEATURES_PATH = os.path.join("data", "features.csv")
DEPTH_PATH = os.path.join("results", "tree_depth.csv")
DEFAULT_DEPTH = 10

EXAMPLES = [
    "https://www.google.com",
    "https://www.google.com/search?q=cats",
    "http://192.168.10.5/paypal/login/verify.php?id=123",
    "http://secure-login.account-update.example.com.bad-site.ru/webscr?cmd=_login",
    "http://www.google.com@evil-site.tk/signin",
]


def best_depth():
    # use the depth picked by run_experiments.py if it has been run
    if not os.path.exists(DEPTH_PATH):
        return DEFAULT_DEPTH
    with open(DEPTH_PATH, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return int(max(rows, key=lambda row: float(row["cv_f1"]))["depth"])


def train_models():
    print("Training the models...")
    _, _, X, y = load_features(FEATURES_PATH)
    train, _ = train_test_split(y)
    X_train, y_train = take(X, train), take(y, train)
    depth = best_depth()
    models = {
        "Naive Bayes": NaiveBayes(),
        "Naive Bayes (binned)": NaiveBayes(binned=True),
        "Fuzzy (Godel)": FuzzyClassifier("godel"),
        "Fuzzy (Goguen)": FuzzyClassifier("goguen"),
        f"Decision tree (depth {depth})": DecisionTree(depth),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    print(f"Done, trained on {len(train)} URLs.\n")
    return models


def score_of(model, x):
    if hasattr(model, "predict_proba"):
        return f"{model.predict_proba(x):.3f}"
    if hasattr(model, "score"):
        return f"{model.score(x):.3f}"
    return "  -  "


def check_url(models, url):
    # a browser treats a typed address like "carleton.ca" as https, so we do the same
    if "://" not in url:
        url = "https://" + url
    x = extract_features(url)
    print(f"\nURL: {url}")
    print("Features: " + ", ".join(f"{name}={value:g}" for name, value in zip(FEATURE_NAMES, x)))
    print(f"\n{'model':<26}{'answer':<12}{'score':<8}reason")
    for name, model in models.items():
        answer = "PHISHING" if model.predict(x) else "legit"
        print(f"{name:<26}{answer:<12}{score_of(model, x):<8}{model.reason(x)}")
    print()


def main():
    models = train_models()
    print("Type a URL to check it, 'examples' to run some examples, or 'quit' to stop.")
    while True:
        url = input("> ").strip()
        if url.lower() in ("quit", "exit", "q"):
            break
        if url.lower() in ("example", "examples"):
            for example in EXAMPLES:
                check_url(models, example)
        elif url and "." not in url:
            print("That doesn't look like a URL, try something like https://www.example.com\n")
        elif url:
            check_url(models, url)


if __name__ == "__main__":
    main()
