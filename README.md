# Detecting Phishing URLs with Naive Bayes, Fuzzy Rules and Decision Trees

COMP 3106 (Fall 2026) final project. Hari Jeyaseelan and Praveen Nanthaseelan.

We classify a URL as phishing or legitimate using only the text of the URL. We compute 12 features from each URL and compare three methods on the same features:

- Naive Bayes (our own implementation)
- A fuzzy rule-based system (our own implementation)
- A decision tree (scikit-learn)

## Setup

```
pip install -r requirements.txt
```

Then follow the steps in [data/README.md](data/README.md) to download the dataset and build `data/features.csv`.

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
src/features.py        feature extraction
src/data.py            loading data, train/test split, 5-fold CV, unseen-domain split
extract_features.py    builds data/features.csv from the raw dataset
results/               output tables and figures
```
