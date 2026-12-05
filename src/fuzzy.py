"""Fuzzy rule-based classifier.

Each number feature gets a "low" and a "high" trapezoid membership function. The
ramp goes from the average legitimate value to the average phishing value, both
taken from the training data. Yes/no features are used directly (0 or 1).

Rules are combined with either the Godel norms (min/max) or the Goguen norms
(product / probabilistic sum). The final score is the centre of area of the two
outputs, legitimate = 0 and phishing = 1, so it is a number from 0 to 1.
"""

import math
import statistics

from src.features import BINARY_FEATURES, FEATURE_NAMES

INF = math.inf


def trapezoid(x, a, b, c, d):
    # 0 before a, rises from a to b, 1 from b to c, falls from c to d, 0 after d
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


NORMS = {
    "godel": (min, max),
    "goguen": (lambda x, y: x * y, lambda x, y: x + y - x * y),
}

# (name, consequent, description, antecedent)
# antecedent: ("and"/"or", [terms]), each term is (feature, "high"/"low"/"yes"/"no")
RULES = [
    ("R1", 1, "long URL and many digits",
     ("and", [("url_length", "high"), ("num_digits", "high")])),
    ("R2", 1, "host is an IP address",
     ("and", [("has_ip", "yes")])),
    ("R3", 1, "has '@' or an extra '//'",
     ("or", [("has_at", "yes"), ("has_double_slash", "yes")])),
    ("R4", 1, "no HTTPS and suspicious words",
     ("and", [("is_https", "no"), ("num_suspicious_words", "high")])),
    ("R5", 1, "many hyphens and many subdomains",
     ("and", [("num_hyphens", "high"), ("num_subdomains", "high")])),
    ("R6", 1, "many special characters and long URL",
     ("and", [("num_special", "high"), ("url_length", "high")])),
    ("R7", 1, "no HTTPS and long host name",
     ("and", [("is_https", "no"), ("host_length", "high")])),
    ("R8", 0, "HTTPS, short URL and few digits",
     ("and", [("is_https", "yes"), ("url_length", "low"), ("num_digits", "low")])),
    ("R9", 0, "HTTPS, few hyphens and few subdomains",
     ("and", [("is_https", "yes"), ("num_hyphens", "low"), ("num_subdomains", "low")])),
]


class FuzzyClassifier:
    def __init__(self, norm="godel"):
        self.t_norm, self.s_norm = NORMS[norm]
        self.norm = norm

    def fit(self, X, y):
        # set the low/high ramps from the class averages in the training data
        self.ramps = {}
        for j, name in enumerate(FEATURE_NAMES):
            if name in BINARY_FEATURES:
                continue
            legit = statistics.mean(row[j] for row, label in zip(X, y) if label == 0)
            phish = statistics.mean(row[j] for row, label in zip(X, y) if label == 1)
            low, high = min(legit, phish), max(legit, phish)
            if high - low < 1e-6:
                high = low + 1
            self.ramps[name] = (low, high)
        return self

    def membership(self, name, term, value):
        if name in BINARY_FEATURES:
            return float(value) if term == "yes" else 1.0 - value
        low, high = self.ramps[name]
        if term == "high":
            return trapezoid(value, low, high, INF, INF)
        return trapezoid(value, -INF, -INF, low, high)

    def rule_strengths(self, x):
        values = dict(zip(FEATURE_NAMES, x))
        strengths = []
        for name, consequent, description, (op, terms) in RULES:
            combine = self.t_norm if op == "and" else self.s_norm
            degrees = [self.membership(f, term, values[f]) for f, term in terms]
            strength = degrees[0]
            for degree in degrees[1:]:
                strength = combine(strength, degree)
            strengths.append((name, consequent, description, strength))
        return strengths

    def score(self, x):
        # combine rules with the same output using the s-norm, then centre of area
        phishing, legit = 0.0, 0.0
        for _, consequent, _, strength in self.rule_strengths(x):
            if consequent == 1:
                phishing = self.s_norm(phishing, strength)
            else:
                legit = self.s_norm(legit, strength)
        if phishing + legit == 0:
            return 0.5
        return phishing / (phishing + legit)

    def predict(self, x):
        return int(self.score(x) >= 0.5)

    def reason(self, x):
        # the strongest rule that agrees with the prediction
        predicted = self.predict(x)
        matching = [r for r in self.rule_strengths(x) if r[1] == predicted]
        name, _, description, strength = max(matching, key=lambda r: r[3])
        if strength == 0:
            return "no rule fired"
        return f"{name}: {description} (strength {strength:.2f})"
