import argparse
import copy
import random
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import data
import metrics

CONFIGS = {
    "rubert_tiny2": {"hf": "cointegrated/rubert-tiny2", "lr": 5e-5, "epochs": 6, "batch": 32},
    "rubert_base": {"hf": "DeepPavlov/rubert-base-cased", "lr": 3e-5, "epochs": 4, "batch": 32},
    "rubert_conv": {"hf": "DeepPavlov/rubert-base-cased-conversational", "lr": 3e-5, "epochs": 4, "batch": 32},
    "ruroberta_large": {"hf": "ai-forever/ruRoberta-large", "lr": 1e-5, "epochs": 4, "batch": 16},
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(tokenizer, frame, batch, max_len, shuffle):
    items = list(zip(frame["text"].tolist(), frame["label"].tolist()))

    def collate(chunk):
        texts, labels = zip(*chunk)
        enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc

    return DataLoader(items, batch_size=batch, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def run(name, seed, max_len, warmup):
    cfg = CONFIGS[name]
    set_seed(seed)
    device = "cuda"
    df = data.load()
    train, val, test = data.split(df, seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg["hf"])
    model = AutoModelForSequenceClassification.from_pretrained(cfg["hf"], num_labels=2).to(device)
    train_loader = make_loader(tokenizer, train, cfg["batch"], max_len, True)
    val_loader = make_loader(tokenizer, val, 64, max_len, False)
    test_loader = make_loader(tokenizer, test, 64, max_len, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    total = len(train_loader) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(warmup * total), total)
    best_f1, best_state, best_epoch = -1.0, None, 0
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
        val_prob = predict(model, val_loader, device)
        f1 = f1_score(val["label"], (val_prob >= 0.5).astype(int), average="macro")
        print(f"{name} seed={seed} epoch={epoch} loss={np.mean(losses):.4f} val_macro_f1={f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, best_epoch, best_val = f1, epoch, val_prob
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    metrics.save_val(name, seed, best_val)
    prob = predict(model, test_loader, device)
    extra = {"val_macro_f1": best_f1, "best_epoch": best_epoch, "train_minutes": (time.time() - start) / 60}
    record = metrics.save(name, seed, test["label"].values, prob, extra)
    print(record, flush=True)
    del model, optimizer
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=data.SEEDS)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--warmup", type=float, default=0.1)
    args = parser.parse_args()
    for name in args.models:
        for seed in args.seeds:
            run(name, seed, args.max_len, args.warmup)
