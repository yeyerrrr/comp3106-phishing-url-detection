"""Loading the data and making the train/test splits."""

import csv
import random

from src.features import FEATURE_NAMES


def load_raw_urls(filepath):
    # PhiUSIIL uses label 1 = legitimate and 0 = phishing.
    # We flip it so that 1 = phishing, since phishing is the class we care about.
    urls, labels = [], []
    with open(filepath, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            urls.append(row["URL"])
            labels.append(1 - int(row["label"]))
    return urls, labels


def load_features(filepath):
    # reads the file made by extract_features.py
    urls, domains, X, y = [], [], [], []
    with open(filepath, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            urls.append(row["url"])
            domains.append(row["domain"])
            X.append([float(row[name]) for name in FEATURE_NAMES])
            y.append(int(row["is_phishing"]))
    return urls, domains, X, y


def train_test_split(y, test_fraction=0.2, seed=3106):
    # stratified: take the same fraction from each class so the ratio stays the same
    rng = random.Random(seed)
    train, test = [], []
    for label in (0, 1):
        indices = [i for i, value in enumerate(y) if value == label]
        rng.shuffle(indices)
        n_test = round(len(indices) * test_fraction)
        test += indices[:n_test]
        train += indices[n_test:]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def domain_split(domains, test_fraction=0.2, seed=3106):
    # every URL from the same domain goes to the same side,
    # so no domain shows up in both train and test
    rng = random.Random(seed)
    by_domain = {}
    for i, domain in enumerate(domains):
        by_domain.setdefault(domain, []).append(i)

    unique_domains = list(by_domain)
    rng.shuffle(unique_domains)

    target = test_fraction * len(domains)
    train, test = [], []
    for domain in unique_domains:
        if len(test) < target:
            test += by_domain[domain]
        else:
            train += by_domain[domain]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def k_folds(indices, k=5, seed=3106):
    # returns k (train, validation) pairs from the given indices
    indices = list(indices)
    random.Random(seed).shuffle(indices)
    folds = [indices[i::k] for i in range(k)]
    pairs = []
    for i in range(k):
        validation = folds[i]
        train = [index for j, fold in enumerate(folds) if j != i for index in fold]
        pairs.append((train, validation))
    return pairs


def take(items, indices):
    return [items[i] for i in indices]
