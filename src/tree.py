"""Decision tree from scikit-learn, with the max depth picked by cross-validation."""

from sklearn.tree import DecisionTreeClassifier, export_text

from src.data import k_folds, take
from src.evaluate import metrics
from src.features import FEATURE_NAMES

MAX_REASON_STEPS = 4


class DecisionTree:
    def __init__(self, max_depth=None):
        self.model = DecisionTreeClassifier(max_depth=max_depth, random_state=3106)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, x):
        return int(self.model.predict([x])[0])

    def predict_proba(self, x):
        # fraction of phishing training URLs in the leaf this URL ends up in
        return float(self.model.predict_proba([x])[0][1])

    def predict_many(self, X):
        return [int(p) for p in self.model.predict(X)]

    def reason(self, x):
        # the splits the URL went through on its way down the tree
        tree = self.model.tree_
        node = 0
        steps = []
        while tree.children_left[node] != -1:
            name = FEATURE_NAMES[tree.feature[node]]
            threshold = tree.threshold[node]
            value = x[tree.feature[node]]
            if value <= threshold:
                steps.append(f"{name} <= {threshold:g}")
                node = tree.children_left[node]
            else:
                steps.append(f"{name} > {threshold:g}")
                node = tree.children_right[node]
        # only show the first few splits, since a deep tree can have 20+
        if len(steps) > MAX_REASON_STEPS:
            hidden = len(steps) - MAX_REASON_STEPS
            steps = steps[:MAX_REASON_STEPS] + [f"... ({hidden} more)"]
        return " -> ".join(steps)

    def rules_text(self, max_depth=4):
        return export_text(self.model, feature_names=FEATURE_NAMES, max_depth=max_depth)


def tune_depth(X, y, train_indices, depths, k=5):
    # average F1 over the k folds for each depth, returns the best depth and all scores
    scores = {}
    for depth in depths:
        fold_f1 = []
        for fold_train, fold_val in k_folds(train_indices, k):
            tree = DecisionTree(depth).fit(take(X, fold_train), take(y, fold_train))
            predictions = tree.predict_many(take(X, fold_val))
            fold_f1.append(metrics(take(y, fold_val), predictions)["f1"])
        scores[depth] = sum(fold_f1) / len(fold_f1)
    best = max(scores, key=scores.get)
    return best, scores
