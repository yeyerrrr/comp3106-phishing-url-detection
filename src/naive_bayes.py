"""Naive Bayes classifier, done the same way as Assignment 2.

Number features use a normal distribution per class (mean and standard deviation).
Yes/no features use frequency counts: P(feature = 1 | class).

With binned=True, the small count features (dots, hyphens, digits, ...) also use
frequency counts, after grouping them into 0, 1, 2 and 3+. Only the two length
features stay as normal distributions.
"""

import math
import statistics

from src.features import BINARY_FEATURES, FEATURE_NAMES

CLASSES = (0, 1)  # 0 = legitimate, 1 = phishing
MIN_STD = 1e-3
COUNT_FEATURES = {"num_dots", "num_hyphens", "num_digits", "num_subdomains",
                  "num_special", "num_suspicious_words"}
NUM_BINS = 4  # 0, 1, 2, 3+


def normal_pdf(x, mean, std):
    return math.exp(-0.5 * ((x - mean) / std) ** 2) / math.sqrt(2 * math.pi * std ** 2)


def to_bin(x):
    return min(int(x), NUM_BINS - 1)


class NaiveBayes:
    def __init__(self, binned=False):
        self.binned = binned

    def uses_bins(self, name):
        return self.binned and name in COUNT_FEATURES

    def fit(self, X, y):
        self.priors = {}
        self.stats = {}
        for label in CLASSES:
            rows = [row for row, value in zip(X, y) if value == label]
            self.priors[label] = len(rows) / len(X)
            columns = list(zip(*rows))
            stats = []
            for name, column in zip(FEATURE_NAMES, columns):
                if name in BINARY_FEATURES:
                    # add-one smoothing so a value never seen in training doesn't give a probability of 0
                    stats.append((sum(column) + 1) / (len(column) + 2))
                elif self.uses_bins(name):
                    counts = [1] * NUM_BINS  # add-one smoothing again
                    for value in column:
                        counts[to_bin(value)] += 1
                    stats.append([count / sum(counts) for count in counts])
                else:
                    stats.append((statistics.mean(column), max(statistics.stdev(column), MIN_STD)))
            self.stats[label] = stats
        return self

    def feature_likelihood(self, label, j, x):
        if FEATURE_NAMES[j] in BINARY_FEATURES:
            p_one = self.stats[label][j]
            return p_one if x == 1 else 1 - p_one
        if self.uses_bins(FEATURE_NAMES[j]):
            return self.stats[label][j][to_bin(x)]
        mean, std = self.stats[label][j]
        return normal_pdf(x, mean, std)

    def log_scores(self, x):
        # we add logs instead of multiplying the probabilities, because multiplying
        # 12 small numbers can round down to 0
        scores = {}
        for label in CLASSES:
            score = math.log(self.priors[label])
            for j, value in enumerate(x):
                score += math.log(max(self.feature_likelihood(label, j, value), 1e-300))
            scores[label] = score
        return scores

    def predict_proba(self, x):
        # P(phishing | x), normalised the same way as in A2
        scores = self.log_scores(x)
        biggest = max(scores.values())
        exps = {label: math.exp(score - biggest) for label, score in scores.items()}
        return exps[1] / sum(exps.values())

    def predict(self, x):
        return int(self.predict_proba(x) >= 0.5)

    def reason(self, x):
        # the feature that pushed the answer the most towards the predicted class
        predicted = self.predict(x)
        other = 1 - predicted
        best_name, best_ratio = None, -math.inf
        for j, value in enumerate(x):
            ratio = (math.log(max(self.feature_likelihood(predicted, j, value), 1e-300))
                     - math.log(max(self.feature_likelihood(other, j, value), 1e-300)))
            if ratio > best_ratio:
                best_name, best_ratio = FEATURE_NAMES[j], ratio
        return f"{best_name} = {x[FEATURE_NAMES.index(best_name)]:g}"
