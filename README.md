# Detecting Phishing URLs with Naive Bayes, Fuzzy Rules and Decision Trees

COMP 3106 (Fall 2026) final project. Hari Jeyaseelan and Praveen Nanthaseelan.

We classify a URL as phishing or legitimate using only the text of the URL, so a link can be checked before the page is opened. We compute 12 features from each URL and compare three methods on the same features:

- **Naive Bayes** (our own implementation, same approach as Assignment 2). We also have a second version that uses frequency counts for the small count features.
- **Fuzzy rule-based system** (our own implementation) with trapezoid membership functions, 9 IF-THEN rules, and both the Godel (min/max) and Goguen (product) norms.
- **Decision tree** (scikit-learn), with the max depth picked by 5-fold cross-validation.

Every model also gives a reason for its answer (the feature, rule or tree splits that decided it).

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

Then download the dataset and build the features (see [data/README.md](data/README.md)):

```
python extract_features.py
```

## Running

| Command | What it does |
|---|---|
| `python extract_features.py` | Builds `data/features.csv` and compares the average feature values of the two classes |
| `python run_experiments.py` | Runs all the experiments (about 2-3 minutes) and saves the results in `results/` |
| `python make_graphs.py` | Makes the graphs from the saved results (run after `run_experiments.py`) |
| `python demo.py` | Type in a URL and see each model's answer, score and reason. Type `examples` for some ready-made URLs or `quit` to stop |

## Experiments

1. **Random split:** 80% train / 20% test (stratified). The tree depth is tuned and all models are compared with 5-fold cross-validation on the 80%, then each model is tested once on the 20%.
2. **Unseen domains:** no website domain is in both the training and the test set, to check that the models are not just remembering domains.
3. **Without `is_https` and `num_special`:** the same random split, but these two features are set to the same value for every URL. In this dataset every legitimate URL uses HTTPS and has no special characters, so this shows how much the models depend on that.

For each model we report the confusion matrix, accuracy, precision, recall and F1 (phishing is the positive class, and phishing recall is the most important number), and the average time to classify one URL.

## Features

| Feature | Description |
|---|---|
| url_length | number of characters in the URL |
| host_length | number of characters in the host name |
| num_dots | number of `.` in the URL |
| num_hyphens | number of `-` in the URL |
| num_digits | number of digits in the URL |
| num_subdomains | parts of the host before the main domain (not counting `www`) |
| num_special | number of `? = & % _ ~` in the URL |
| num_suspicious_words | how many words like "login", "verify" or "account" appear |
| is_https | 1 if the URL starts with `https://` |
| has_ip | 1 if the host is an IP address instead of a domain name |
| has_at | 1 if the URL has an `@` |
| has_double_slash | 1 if there is another `//` after the `http(s)://` part |

## Project structure

```
src/features.py        URL -> 12 features
src/data.py            loading data, train/test split, 5 folds, unseen-domain split
src/naive_bayes.py     naive Bayes (normal distributions + frequency counts)
src/fuzzy.py           fuzzy rule-based classifier (Godel and Goguen norms)
src/tree.py            decision tree and depth tuning
src/evaluate.py        confusion matrix, metrics and timing
extract_features.py    builds data/features.csv from the raw dataset
run_experiments.py     runs all experiments and saves the results
make_graphs.py         makes the graphs for the report
demo.py                interactive demo
results/               result tables, graphs, wrong URLs for each model, tree rules
```

## Dataset

PhiUSIIL Phishing URL Dataset (Prasad and Chandra, 2024), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset. 235,795 URLs (134,850 legitimate, 100,945 phishing). Only the `URL` and `label` columns are used.
