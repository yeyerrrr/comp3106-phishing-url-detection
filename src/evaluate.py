"""Confusion matrix, metrics and timing. Phishing (1) is the positive class."""

import time


def confusion_matrix(y_true, y_pred):
    tp = fp = fn = tn = 0
    for actual, predicted in zip(y_true, y_pred):
        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def metrics(y_true, y_pred):
    tp, fp, fn, tn = confusion_matrix(y_true, y_pred)
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def print_confusion(y_true, y_pred, title=""):
    tp, fp, fn, tn = confusion_matrix(y_true, y_pred)
    if title:
        print(title)
    print(f"{'':>18}{'pred legit':>12}{'pred phish':>12}")
    print(f"{'actual legit':>18}{tn:>12}{fp:>12}")
    print(f"{'actual phish':>18}{fn:>12}{tp:>12}")


def time_per_url(predict, X):
    # average time in milliseconds to classify one URL
    start = time.perf_counter()
    for x in X:
        predict(x)
    return (time.perf_counter() - start) / len(X) * 1000


def average_metrics(results):
    # averages a list of metric dicts, e.g. one per cross-validation fold
    keys = ("accuracy", "precision", "recall", "f1")
    return {key: sum(r[key] for r in results) / len(results) for key in keys}
