# Dataset

We use the **PhiUSIIL Phishing URL Dataset** (Prasad and Chandra, 2024) from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

It has 235,795 URLs (134,850 legitimate, 100,945 phishing). The CSV is about 54 MB, so it is not stored in this repo.

To set it up:

1. Download the zip from the link above and unzip it.
2. Put `PhiUSIIL_Phishing_URL_Dataset.csv` in this `data/` folder.
3. From the repo root, run `python extract_features.py`. This makes `data/features.csv`.

We only use the `URL` and `label` columns. All the other columns in the dataset are ignored, because most of them come from the web page itself and we only want to use the URL text.

In the original file, label 1 means legitimate and 0 means phishing. Our code flips this so that 1 means phishing.
