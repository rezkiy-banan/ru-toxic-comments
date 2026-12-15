import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def compute(y_true, prob, threshold=0.5):
    y_pred = (np.asarray(prob) >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "macro_p": float(p),
        "macro_r": float(r),
        "macro_f1": float(f),
        "toxic_f1": float(f1_score(y_true, y_pred, pos_label=1)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
    }


def save_val(name, seed, prob):
    out = RESULTS_DIR / "runs"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{name}_seed{seed}_valprob.npy", np.asarray(prob, dtype=np.float32))


def save(name, seed, y_true, prob, extra=None):
    out = RESULTS_DIR / "runs"
    out.mkdir(parents=True, exist_ok=True)
    scores = compute(y_true, prob)
    record = {"model": name, "seed": seed, **scores, **(extra or {})}
    (out / f"{name}_seed{seed}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    np.save(out / f"{name}_seed{seed}_prob.npy", np.asarray(prob, dtype=np.float32))
    np.save(out / f"{name}_seed{seed}_true.npy", np.asarray(y_true, dtype=np.int8))
    return record
