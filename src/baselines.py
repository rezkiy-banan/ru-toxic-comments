import argparse

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

import data
import metrics


def mnb(alpha):
    return make_pipeline(CountVectorizer(lowercase=True), MultinomialNB(alpha=alpha))


def word_lr(c):
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return make_pipeline(vec, LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))


def char_lr(c):
    vec = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300000)
    return make_pipeline(vec, LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))


MODELS = {
    "mnb": (mnb, [0.1, 0.3, 1.0]),
    "tfidf_word_lr": (word_lr, [1.0, 3.0, 10.0, 30.0]),
    "tfidf_char_lr": (char_lr, [1.0, 3.0, 10.0, 30.0]),
}


def run(name, seed):
    build, grid = MODELS[name]
    df = data.load()
    train, val, test = data.split(df, seed)
    best_param, best_f1, best_val = None, -1.0, None
    for param in grid:
        model = build(param).fit(train["text"], train["label"])
        val_prob = model.predict_proba(val["text"])[:, 1]
        f1 = f1_score(val["label"], (val_prob >= 0.5).astype(int), average="macro")
        if f1 > best_f1:
            best_param, best_f1, best_val = param, f1, val_prob
    metrics.save_val(name, seed, best_val)
    full = pd.concat([train, val])
    model = build(best_param).fit(full["text"], full["label"])
    prob = model.predict_proba(test["text"])[:, 1]
    record = metrics.save(name, seed, test["label"].values, prob, {"param": best_param, "val_macro_f1": best_f1})
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=data.SEEDS)
    args = parser.parse_args()
    for name in args.models:
        for seed in args.seeds:
            run(name, seed)
