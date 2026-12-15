import json

import numpy as np
import pandas as pd

import data
import metrics

ORDER = [
    ("mnb", "Multinomial NB (BoW)"),
    ("tfidf_word_lr", "TF-IDF words + LogReg"),
    ("tfidf_char_lr", "TF-IDF char n-grams + LogReg"),
    ("rubert_tiny2", "rubert-tiny2"),
    ("rubert_base", "RuBERT-base"),
    ("rubert_conv", "RuBERT-base-conversational"),
    ("ruroberta_large", "ruRoBERTa-large"),
    ("ensemble", "ruRoBERTa-large + TF-IDF char (ours)"),
]
COLUMNS = ["macro_p", "macro_r", "macro_f1", "toxic_f1", "accuracy", "roc_auc"]
ENSEMBLE = ("ruroberta_large", "tfidf_char_lr")
WEIGHTS = np.round(np.arange(0.0, 1.01, 0.05), 2)


def load_runs():
    rows = [json.loads(p.read_text()) for p in (metrics.RESULTS_DIR / "runs").glob("*.json")]
    return pd.DataFrame(rows)


def load_prob(name, seed):
    base = metrics.RESULTS_DIR / "runs" / f"{name}_seed{seed}"
    return np.load(f"{base}_prob.npy"), np.load(f"{base}_true.npy")


def load_val(name, seed):
    return np.load(metrics.RESULTS_DIR / "runs" / f"{name}_seed{seed}_valprob.npy")


def build_ensemble():
    df = data.load()
    for seed in data.SEEDS:
        _, val, _ = data.split(df, seed)
        main, aux = ENSEMBLE
        val_main, val_aux = load_val(main, seed), load_val(aux, seed)
        scores = [metrics.compute(val["label"].values, w * val_main + (1 - w) * val_aux)["macro_f1"] for w in WEIGHTS]
        w = float(WEIGHTS[int(np.argmax(scores))])
        prob_main, y = load_prob(main, seed)
        prob_aux, _ = load_prob(aux, seed)
        metrics.save("ensemble", seed, y, w * prob_main + (1 - w) * prob_aux, {"weight_main": w, "val_macro_f1": max(scores)})


def summary(runs):
    lines = []
    for key, title in ORDER:
        part = runs[runs["model"] == key]
        if part.empty:
            continue
        row = {"model": title, "runs": len(part)}
        for col in COLUMNS:
            row[col] = 100 * part[col].mean()
            row[col + "_std"] = 100 * part[col].std(ddof=0)
        lines.append(row)
    return pd.DataFrame(lines)


def to_markdown(table):
    head = "| Model | P (macro) | R (macro) | F1 (macro) | F1 (toxic) | Accuracy | ROC-AUC |\n|---|---|---|---|---|---|---|\n"
    body = ""
    for _, r in table.iterrows():
        cells = [f"{r[c]:.2f} ± {r[c + '_std']:.2f}" for c in COLUMNS]
        body += f"| {r['model']} | " + " | ".join(cells) + " |\n"
    return head + body


def to_latex(table):
    best = table["macro_f1"].max()
    out = []
    for _, r in table.iterrows():
        cells = []
        for c in COLUMNS[:5]:
            cell = f"{r[c]:.2f}$\\pm${r[c + '_std']:.2f}"
            if c == "macro_f1" and np.isclose(r[c], best):
                cell = "\\textbf{" + cell + "}"
            cells.append(cell)
        out.append(r["model"].replace("&", "\\&") + " & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)


def errors(seed=0, k=6):
    df = data.load()
    _, _, test = data.split(df, seed)
    prob, y = load_prob("ensemble", seed)
    test = test.assign(prob=prob)
    fp = test[(test["label"] == 0)].sort_values("prob", ascending=False).head(k)
    fn = test[(test["label"] == 1)].sort_values("prob").head(k)
    tp = test[(test["label"] == 1)].sort_values("prob", ascending=False).head(k)
    tn = test[(test["label"] == 0)].sort_values("prob").head(k)
    return pd.concat([tp.assign(kind="TP"), tn.assign(kind="TN"), fp.assign(kind="FP"), fn.assign(kind="FN")])


def by_length(seed_list=data.SEEDS):
    df = data.load()
    rows = []
    for seed in seed_list:
        _, _, test = data.split(df, seed)
        lengths = test["text"].str.len().values
        bins = pd.qcut(lengths, 4, labels=["Q1", "Q2", "Q3", "Q4"])
        for name in ["tfidf_char_lr", "rubert_base", "ruroberta_large", "ensemble"]:
            prob, y = load_prob(name, seed)
            for b in ["Q1", "Q2", "Q3", "Q4"]:
                mask = np.asarray(bins == b)
                rows.append({"model": name, "bin": b, "seed": seed, "macro_f1": 100 * metrics.compute(y[mask], prob[mask])["macro_f1"],
                             "max_len": int(lengths[mask].max())})
    res = pd.DataFrame(rows).groupby(["model", "bin"]).agg(macro_f1=("macro_f1", "mean"), max_len=("max_len", "max")).reset_index()
    return res.pivot(index="model", columns="bin", values="macro_f1"), res.groupby("bin")["max_len"].max()


if __name__ == "__main__":
    build_ensemble()
    runs = load_runs()
    table = summary(runs)
    out = metrics.RESULTS_DIR
    (out / "results.md").write_text(to_markdown(table))
    (out / "results_table.tex").write_text(to_latex(table))
    table.to_csv(out / "results.csv", index=False)
    pivot, edges = by_length()
    pivot.round(2).to_csv(out / "by_length.csv")
    edges.to_csv(out / "length_bins.csv")
    errors().to_csv(out / "examples.csv", index=False)
    print(to_markdown(table))
    print(pivot.round(2))
    print(edges)
