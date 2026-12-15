import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "labeled.csv"
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/blackmoon/russian-language-toxic-comments"
SEEDS = [0, 1, 2]


def download():
    if CSV_PATH.exists():
        return CSV_PATH
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(KAGGLE_URL) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extract("labeled.csv", DATA_DIR)
    return CSV_PATH


def normalize(text):
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load():
    download()
    df = pd.read_csv(CSV_PATH)
    df = df.rename(columns={"comment": "text", "toxic": "label"})
    df["text"] = df["text"].astype(str).map(normalize)
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def split(df, seed, test_size=0.2, val_size=0.1):
    train, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    train, val = train_test_split(train, test_size=val_size, stratify=train["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


if __name__ == "__main__":
    df = load()
    print(df.shape)
    print(df["label"].value_counts())
