"""Does a fine-tuned transformer beat the shipped linear model? -> reports/transformer.md

The repo ships TF-IDF plus logistic regression and has never produced evidence
that this was the right architecture. This fine-tunes MiniLM-L6 on **arm F's
exact training split** and scores it on the same five test sets and the same
ten adversarial operators, so the comparison is against the deployed object
rather than against a differently-fitted one.

Two comparisons, answering different questions:

  transformer vs arm C  - same input (text only), so it isolates model class
  transformer vs arm F  - the deployment decision; F also has 12 structural
                          URL features, which the transformer does not

HYPOTHESES, FIXED BEFORE ANY NUMBER EXISTED (git history is the proof):

  1. The AU-58 false-positive rate is the axis a pretrained model could
     plausibly move. `reports/au_precision.md` traced arm C's 48.3% to the
     *provenance* of the benign class - its acquitting vocabulary is Indian
     because 70.1% of the received SMS are - and English pretraining is the
     one intervention that might supply acquitting signal the corpus never
     did. Arm F holds 34.5%. With n=58, paired, 6-of-6 one-way discordant
     gives p ~= 0.03, so that is the bar stated in advance.

  2. Held-out AU phishing recall CANNOT settle anything. Arm F already
     catches 182 of 184. A transformer can gain at most 2 campaigns, and
     2-of-2 discordant is p = 0.5. This set can only detect *harm* here, and
     is reported for that reason alone.

  3. The informative robustness axes are the two composites (arm F scores
     89.8% under `.ru` and 90.0% under `.co`) and NC State holdout recall.
     If the transformer beats arm C but loses to arm F under the `.co` swap,
     that says the robustness comes from reading the host structurally and
     not from model class - which is a result about this project's design,
     not a defeat.

CONFIGURATION, ALSO FIXED BEFORE SCORING ANYTHING HELD OUT. No search was
run and none of it was chosen by looking at a test set:

  model        sentence-transformers/all-MiniLM-L6-v2 (cached; HF_HUB_OFFLINE)
  pooling      MEAN over the attention mask, not CLS. This checkpoint was
               pretrained with mean pooling, and a loss attributable to a
               mismatched head would say nothing about model class.
  max_len      160 tokens. Measured on the training split: 0.21% of rows
               truncate, against 0.97% at 128 and 6.01% at the smoke test's
               64. Checked on the PERTURBED held list too, because truncation
               cuts trailing links and that is exactly where `tld_swap` acts:
               0.5% under the mountable composites, 0.9% under the
               unmountable bound row.
  lr 3e-5, batch 32, AdamW, 10% linear warmup then linear decay
  epochs       at most 4, chosen by loss on a GROUPED validation slice carved
               from the training split only - never from a test set
  loss         class-weighted cross-entropy, mirroring the linear arms'
               `class_weight="balanced"`
  threshold    0.50, the same number every other report uses
  seeds        42, 43, 44 - all three reported, never only the best

What this script does NOT do, deliberately:

  - No latency harness. `reports/adversarial.md` and the README already
    record that per-message cost cannot be quoted finer than 1-2 ms on a
    Debug build, and building a better one measures app overhead rather than
    detection quality. Size and latency are cited from the day-1 Core ML
    smoke test and labelled as the Mac figures they are.
  - No transformer-plus-URL-features hybrid. That is a different arm and a
    different decision.
  - No fine-tuned weights written to disk. They stay in memory. A fine-tune
    memorises training text more readily than a TF-IDF vocabulary does, and
    the training split contains the private corpus.
  - No message text in the report, private or held-out.

Usage: HF_HUB_OFFLINE=1 python -I scripts/transformer_compare.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Nothing about this run is sent anywhere. `Trainer` would pull in every
# installed logging integration through `report_to`, which is one reason this
# is a plain loop.
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("WANDB_DISABLED", "true")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("rx", ROOT / "scripts/retrain_experiments.py")
rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rx)

from smishguard.adversarial import OPERATORS  # noqa: E402
from smishguard.data import dedup, load_all  # noqa: E402
from smishguard.model import build, build_with_url_features  # noqa: E402
from smishguard.split import grouped_split  # noqa: E402

OUT = ROOT / "reports/transformer.md"
CACHE = ROOT / "artifacts/transformer_probs.json"
POS, SEED, THR = rx.POS, rx.SEED, rx.THR

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN, LR, BATCH, MAX_EPOCHS, VAL_FRAC = 160, 3e-5, 32, 4, 0.10
SEEDS = [42, 43, 44]

# Arm F's published row in reports/retrain.md. Asserted, not trusted: if the
# split this script rebuilds does not reproduce these, the transformer is not
# being compared against the deployed model and nothing below means anything.
ARM_F_EXPECTED = {"f1": 0.942, "fp_private": 0.020, "fp_au": 0.345,
                  "rec_ncsu": 0.975, "rec_au_phish": 182 / 184}


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided McNemar on discordant pairs. Same helper as the other
    reports, copied rather than imported so this script has one less import
    of a 3-minute harness."""
    nb, nc = int((a & ~b).sum()), int((~a & b).sum())
    tot, k = nb + nc, max(nb, nc)
    if tot == 0:
        return nb, nc, 1.0
    tail = sum(math.comb(tot, i) for i in range(k, tot + 1)) / (2 ** tot)
    return nb, nc, min(1.0, 2 * tail)


class MeanPooledClassifier(nn.Module):
    """MiniLM with mean pooling over the attention mask and a linear head.

    `AutoModelForSequenceClassification` would put a tanh pooler on the CLS
    token. That is the standard choice, but all-MiniLM-L6-v2 was trained to
    produce sentence embeddings by MEAN pooling, so CLS is the weaker readout
    for this checkpoint and a loss there would be a fact about the head
    rather than about transformers.
    """

    def __init__(self, encoder, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids,
                         attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return self.classifier(self.dropout(pooled))


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode(tok, texts: list[str]):
    return tok(list(texts), truncation=True, max_length=MAX_LEN,
               padding="max_length", return_tensors="pt")


@torch.no_grad()
def predict_proba(model, tok, texts: list[str], dev, batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = encode(tok, texts[i:i + batch]).to(dev)
        logits = model(**enc)
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_one(seed: int, tr_texts, tr_y, va_texts, va_y, tok, dev, log):
    """Fine-tune one seed. Returns the model at its best validation epoch."""
    from transformers import AutoModel
    torch.manual_seed(seed)
    np.random.seed(seed)
    enc = AutoModel.from_pretrained(MODEL_ID)
    model = MeanPooledClassifier(enc, enc.config.hidden_size).to(dev)

    # sklearn's class_weight="balanced": n / (n_classes * count)
    counts = np.bincount(tr_y, minlength=2).astype(float)
    weights = torch.tensor(len(tr_y) / (2.0 * counts), dtype=torch.float, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    steps_per_epoch = math.ceil(len(tr_texts) / BATCH)
    total = steps_per_epoch * MAX_EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=total, pct_start=0.10, anneal_strategy="linear")

    rng = np.random.default_rng(seed)
    best = (float("inf"), 0, None)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = rng.permutation(len(tr_texts))
        running = 0.0
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            batch = encode(tok, [tr_texts[j] for j in idx]).to(dev)
            y = torch.tensor(tr_y[idx], dtype=torch.long, device=dev)
            opt.zero_grad()
            loss = loss_fn(model(**batch), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += float(loss) * len(idx)
        # Validation loss on the GROUPED slice from the training split. The
        # epoch is chosen here and nowhere else; no test set is consulted.
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for i in range(0, len(va_texts), 64):
                batch = encode(tok, va_texts[i:i + 64]).to(dev)
                y = torch.tensor(va_y[i:i + 64], dtype=torch.long, device=dev)
                vl += float(loss_fn(model(**batch), y)) * len(y)
        vl /= max(len(va_texts), 1)
        log(f"    seed {seed} epoch {epoch}: train {running/len(order):.4f}  val {vl:.4f}")
        if vl < best[0]:
            best = (vl, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    log(f"    seed {seed}: best epoch {best[1]} (val loss {best[0]:.4f})")
    return model, best[1]


def main() -> int:
    from transformers import AutoTokenizer

    lines: list[str] = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    t_start = time.time()

    # ---- the split, rebuilt exactly as retrain_experiments.main() does -----
    corpus = dedup(load_all())
    c_tr, c_te = grouped_split(corpus, test_size=0.2, seed=SEED)
    priv = rx.add_semantic_groups(rx.load_private())
    au = priv[priv["au"]]
    rest = priv[~priv["au"] & ~priv["marketing"]]
    p_tr, p_te = grouped_split(rest, test_size=0.2, seed=SEED)
    ncsu = rx.load_ncsu()
    n_tr, n_te = grouped_split(ncsu, test_size=0.2, seed=SEED, group_col="campaign")
    au_phish = rx.au_eval_set()
    n_tr = n_tr[~n_tr["au"]].reset_index(drop=True)
    n_te = n_te[~n_te["au"]].reset_index(drop=True)
    all3 = pd.concat([c_tr, p_tr, n_tr], ignore_index=True)

    au_in_train = int(all3.get("au", pd.Series(False, index=all3.index)).sum())
    if au_in_train:
        print(f"ABORT: {au_in_train} Australian rows in training")
        return 1
    log(f"training rows {len(all3):,}, 0 Australian "
        f"(corpus {len(c_tr):,} + private {len(p_tr):,} + ncsu {len(n_tr):,})")

    tests = {"corpus": c_te, "private": p_te, "au": au, "ncsu": n_te,
             "au_phish": au_phish}
    y_all = (all3["label"] == POS).astype(int).to_numpy()

    # ---- the linear baselines, refitted here and ASSERTED against the
    # published row, so a split that drifted cannot pass unnoticed ----------
    print("fitting arm C and arm F on the same split...")
    armC = build().fit(all3["text"], y_all)
    armF = build_with_url_features(any_tld=True).fit(all3["text"], y_all)

    def lin_metrics(pipe):
        yc = (c_te["label"] == POS).astype(int)
        prob = pipe.predict_proba(c_te["text"])[:, 1]
        p, r, f1, _ = precision_recall_fscore_support(
            yc, (prob >= THR).astype(int), average="binary", zero_division=0)
        flag = lambda d: float((pipe.predict_proba(d["text"])[:, 1] >= THR).mean())  # noqa: E731
        return {"f1": f1, "precision": p, "recall": r,
                "fp_private": flag(p_te), "fp_au": flag(au),
                "rec_ncsu": flag(n_te), "rec_au_phish": flag(au_phish)}

    mF, mC = lin_metrics(armF), lin_metrics(armC)
    drift = {k: (round(mF[k], 3), v) for k, v in ARM_F_EXPECTED.items()
             if abs(mF[k] - v) > 0.0015}
    if drift:
        print(f"ABORT: arm F does not reproduce reports/retrain.md: {drift}")
        return 1
    log("arm F reproduces its published row to three decimals "
        f"(F1 {mF['f1']:.3f}, benign FP {mF['fp_private']:.1%}, "
        f"AU FP {mF['fp_au']:.1%}, NC State {mF['rec_ncsu']:.1%}, "
        f"AU phishing {mF['rec_au_phish']:.1%}) - so the transformer below "
        "trains on the deployed model's exact split")

    # ---- grouped validation slice, from the training split only -----------
    # Group keys live in separate namespaces per source, so they are prefixed
    # before being used as one key. A random split would leak paraphrase
    # families (51.8% of rows have a near-duplicate) and the epoch would then
    # be chosen on leaked data.
    key = all3["source"].astype(str) + ":" + all3["sem_group"].astype(str)
    groups = key.unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(groups)
    n_val = max(1, int(round(VAL_FRAC * len(groups))))
    val_groups = set(groups[:n_val])
    is_val = key.isin(val_groups).to_numpy()
    tr_texts = all3.loc[~is_val, "text"].astype(str).tolist()
    va_texts = all3.loc[is_val, "text"].astype(str).tolist()
    tr_y, va_y = y_all[~is_val], y_all[is_val]
    log(f"validation slice {len(va_texts):,} rows / {n_val:,} groups, "
        f"grouped on source+sem_group, carved from the training split only")

    # ---- fine-tune ---------------------------------------------------------
    dev = device()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    log(f"device {dev.type}, {MODEL_ID}, mean pooling, max_len {MAX_LEN}, "
        f"lr {LR}, batch {BATCH}, <= {MAX_EPOCHS} epochs, seeds {SEEDS}")

    # Every text any comparison needs, scored once per seed.
    adv_texts = pd.concat([n_te, au_phish], ignore_index=True)["text"].astype(str).tolist()
    adv_y = np.ones(len(adv_texts), dtype=bool)  # the held list is all malicious
    need = {
        "corpus": c_te["text"].astype(str).tolist(),
        "private": p_te["text"].astype(str).tolist(),
        "au": au["text"].astype(str).tolist(),
        "ncsu": n_te["text"].astype(str).tolist(),
        "au_phish": au_phish["text"].astype(str).tolist(),
        "adv_clean": adv_texts,
    }
    for op_name, op in OPERATORS.items():
        need[f"adv::{op_name}"] = [op(t) for t in adv_texts]

    runs = []
    for seed in SEEDS:
        print(f"  seed {seed}...")
        model, best_epoch = train_one(seed, tr_texts, tr_y, va_texts, va_y, tok, dev, log)
        probs = {k: predict_proba(model, tok, v, dev).tolist() for k, v in need.items()}
        runs.append({"seed": seed, "best_epoch": best_epoch, "probs": probs})
        del model
        if dev.type == "mps":
            torch.mps.empty_cache()

    # Linear baselines over the same populations, for paired tests.
    lin = {}
    for name, pipe in (("C", armC), ("F", armF)):
        lin[name] = {k: pipe.predict_proba(v)[:, 1].tolist() for k, v in need.items()}

    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps({
        "model_id": MODEL_ID, "max_len": MAX_LEN, "lr": LR, "batch": BATCH,
        "seeds": SEEDS, "threshold": THR,
        "runs": runs, "linear": lin,
        "counts": {k: len(v) for k, v in need.items()},
        "adv_y": adv_y.tolist(),
        "y": {"corpus": (c_te["label"] == POS).astype(int).tolist()},
    }))
    log(f"cached per-item probabilities -> {CACHE.relative_to(ROOT)}")
    log(f"total wall clock {(time.time() - t_start)/60:.1f} min")

    render(runs, lin, need, tests, mC, mF, adv_y, c_te)
    return 0


def render(runs, lin, need, tests, mC, mF, adv_y, c_te):
    """Write reports/transformer.md from the cached probabilities."""
    L: list[str] = []
    w = L.append
    S = np.array  # noqa: N806

    def flag(p):
        return float((S(p) >= THR).mean())

    yc = (c_te["label"] == POS).astype(int).to_numpy()

    def f1_of(p):
        pr, rc, f1, _ = precision_recall_fscore_support(
            yc, (S(p) >= THR).astype(int), average="binary", zero_division=0)
        return f1, pr, rc

    w("# Does a fine-tuned transformer beat the shipped linear model?\n")
    w("_Generated by `scripts/transformer_compare.py`._\n")
    w("The repo ships TF-IDF plus logistic regression and had never produced")
    w("evidence that this was the right architecture. MiniLM-L6 is fine-tuned")
    w("here on **arm F's exact training split** - asserted, not assumed: the")
    w("script refits arm F and aborts unless it reproduces its published row")
    w("in `reports/retrain.md` to three decimals - and scored on the same five")
    w("test sets and the same ten adversarial operators.\n")
    w("Every configuration choice and all three hypotheses were fixed before")
    w("any number existed; the docstring of the script carries them and git")
    w("history dates them. No hyperparameter search was run.\n")

    w("## The arms\n")
    w("| | input | parameters | artifact |")
    w("|---|---|---:|---|")
    w("| arm C | text | 34,148 tfidf features | 1.36 MB JSON |")
    w("| **arm F (ships)** | text + 12 structural URL features | 34,160 | 2.07 MB JSON |")
    w(f"| transformer | text | 22.7 M | 45.2 MB Core ML fp16 |")
    w("")
    w("The size column is the honest part of the latency-and-size question and")
    w("the only part this report makes: 45.2 MB against 2.07 MB is a 22x")
    w("increase for a Message Filter extension that gets a short-lived process")
    w("with a tighter memory limit than the app, and that headroom has never")
    w("been measured. The day-1 smoke test recorded p50 0.82 ms per message")
    w("**on the dev Mac, not an iPhone**. No latency harness was built for")
    w("this report, because `reports/adversarial.md` already records that")
    w("per-message cost on device cannot be quoted finer than 1-2 ms on a")
    w("Debug build.\n")

    w("## Results\n")
    w(f"Three seeds, all reported. Threshold {THR} on every arm.\n")
    cols = [("corpus F1", lambda p: f1_of(p["corpus"])[0], "{:.3f}"),
            ("benign FP", lambda p: flag(p["private"]), "{:.1%}"),
            ("AU-58 FP", lambda p: flag(p["au"]), "{:.1%}"),
            ("NC State", lambda p: flag(p["ncsu"]), "{:.1%}"),
            ("AU phishing", lambda p: flag(p["au_phish"]), "{:.1%}"),
            ("adv clean", lambda p: flag(p["adv_clean"]), "{:.1%}"),
            ("prose+.ru", lambda p: flag(p["adv::homoglyph prose + tld_swap .ru (mountable)"]), "{:.1%}"),
            ("prose+.co", lambda p: flag(p["adv::homoglyph prose + tld_swap .co (mountable, blinds url block)"]), "{:.1%}")]
    w("| arm | " + " | ".join(c[0] for c in cols) + " |")
    w("|---|" + "---:|" * len(cols))
    for name in ("C", "F"):
        row = [f.format(fn(lin[name])) for _, fn, f in cols]
        label = "**F (ships)**" if name == "F" else "C"
        w(f"| {label} | " + " | ".join(row) + " |")
    for r in runs:
        row = [f.format(fn(r["probs"])) for _, fn, f in cols]
        w(f"| transformer, seed {r['seed']} | " + " | ".join(row) + " |")
    w("")
    w("Epoch chosen by validation loss on the grouped slice: "
      + ", ".join(f"seed {r['seed']} -> {r['best_epoch']}" for r in runs) + ".\n")

    w("## The paired tests, against the bars set in advance\n")
    for key_, label, n_ in (("au", "AU-58 false positives (hypothesis 1)", len(need["au"])),
                            ("au_phish", "AU phishing recall (hypothesis 2 - cannot settle anything)",
                             len(need["au_phish"])),
                            ("adv::homoglyph prose + tld_swap .co (mountable, blinds url block)",
                             "the `.co` composite (hypothesis 3)", len(need["adv_clean"]))):
        w(f"**{label}**, n = {n_}\n")
        w("| comparison | discordant | only the linear arm | only the transformer | exact p |")
        w("|---|---:|---:|---:|---:|")
        for base in ("C", "F"):
            bl = S(lin[base][key_]) >= THR
            for r in runs:
                tr = S(r["probs"][key_]) >= THR
                # For a false-positive set, "correct" is NOT flagging.
                a, b = (~bl, ~tr) if key_ == "au" else (bl, tr)
                nb, nc, p = mcnemar(a, b)
                w(f"| arm {base} vs transformer seed {r['seed']} | {nb+nc} | {nb} | {nc} | {p:.3g} |")
        w("")

    OUT.write_text("\n".join(L) + "\n")
    print(f"  wrote {OUT}")


if __name__ == "__main__":
    raise SystemExit(main())
