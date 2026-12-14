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

  - (Added 2026-12-14, AFTER the first three seeds were scored.) Seed 45 was
    run for both arms because hybrid seed 43 landed 5.9 and 7.5 points below the other
    two hybrid seeds under the `.co` composite, and three seeds cannot say
    whether that is an outlier. Seed 45 is POST HOC by construction and is
    flagged as such wherever it carries a conclusion. It did not answer the
    question it was run for - one low seed in four still cannot separate a
    rare failure from a frequent one - and it withdrew hypothesis 3's
    conclusion instead, which nothing predicted. The `seeds` line below is
    left as written.

What this script does NOT do, deliberately:

  - No latency harness. `reports/adversarial.md` and the README already
    record that per-message cost cannot be quoted finer than 1-2 ms on a
    Debug build, and building a better one measures app overhead rather than
    detection quality. Size and latency are cited from the day-1 Core ML
    smoke test and labelled as the Mac figures they are.
  - (Superseded 2026-12-14.) The hybrid IS now built, as `--hybrid`, because
    hypothesis 3 implied it is where the gains would be. Its own hypotheses,
    also fixed before it was run:

      H4. The `.co` composite is where a hybrid should show up at all. Arm F
          holds 90.0% and the text-only transformer 86.2-88.5%. If the 12
          structural features are what carries that robustness, the hybrid
          should reach arm F's level; if it does not, the features need the
          linear model's inductive bias and not merely the information.

      H5. The AU-58 false-positive rate is the only axis where a hybrid could
          produce a *new* win rather than recovering arm F's. The features
          took arm C from 48.3% to 34.5%, so landing near 34.5% is the
          expected outcome and beating it is the interesting one.

      DECISION RULE, STATED IN ADVANCE: AU-58 false positives span 5.2 points
      across the text-only transformer's three seeds (34.5% to 39.7%, i.e.
      20 to 23 of 58). A hybrid-vs-arm-F difference smaller than that, across
      three seeds, is NOT interpretable and will not be called a result. And
      a win still has to clear the 22x artifact size, which no accuracy
      number addresses.

    Fusion design, so a null result cannot be blamed on it: the 12 features
    are concatenated RAW to the mean-pooled embedding and read by the linear
    head - late fusion, the direct analogue of arm F's `FeatureUnion`. They
    are not standardised, because arm F does not standardise them either: its
    tfidf block is L2-normalised to entries around 0.1-0.3 while its url
    block is raw counts up to about 5, so arm F already runs with the url
    block at the larger magnitude and that is the contract being mirrored.
    Dropout applies to the embedding half only; dropping `brand_verified` at
    random is not a regularisation anyone chose.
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
# `--seeds 45,46` trains only those and MERGES them into the cache, so adding a
# seed to resolve a spread does not mean refitting the ones already measured.
# Nothing else about the configuration may vary between seeds - that is the
# whole point of a seed - so there is no flag for anything else.
SEEDS = [42, 43, 44]
for _a in sys.argv[1:]:
    if _a.startswith("--seeds="):
        SEEDS = [int(x) for x in _a.split("=", 1)[1].split(",")]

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

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        # The BERT tokeniser emits `token_type_ids`; for single-sentence input
        # they are all zeros, but they are forwarded rather than dropped so
        # the encoder is called exactly as it was pretrained.
        kw = {} if token_type_ids is None else {"token_type_ids": token_type_ids}
        h = self.encoder(input_ids=input_ids,
                         attention_mask=attention_mask, **kw).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return self.classifier(self.dropout(pooled))


class HybridClassifier(nn.Module):
    """MiniLM mean-pooled, with arm F's 12 structural URL features concatenated
    raw and read by the same linear head.

    Late fusion at the head is the direct analogue of arm F's `FeatureUnion`:
    the url block never passes through the encoder, so the comparison isolates
    "does the transformer have the information" from "does it have the right
    inductive bias for it".
    """

    def __init__(self, encoder, hidden: int, n_url: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden + n_url, 2)

    def forward(self, input_ids, attention_mask, url_features, token_type_ids=None):
        kw = {} if token_type_ids is None else {"token_type_ids": token_type_ids}
        h = self.encoder(input_ids=input_ids,
                         attention_mask=attention_mask, **kw).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        # Dropout on the embedding half only.
        return self.classifier(torch.cat([self.dropout(pooled), url_features], dim=-1))


def url_matrix(texts: list[str]) -> np.ndarray:
    """Arm F's 12 features - `URL_RE_ANY_TLD`, the parser the phone runs."""
    from smishguard.urlfeat import matrix
    return np.asarray(matrix(list(texts), any_tld=True), dtype=np.float32)


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode(tok, texts: list[str]):
    return tok(list(texts), truncation=True, max_length=MAX_LEN,
               padding="max_length", return_tensors="pt")


@torch.no_grad()
def predict_proba(model, tok, texts: list[str], dev, batch: int = 64,
                  url: np.ndarray | None = None) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = encode(tok, texts[i:i + batch]).to(dev)
        if url is not None:
            enc["url_features"] = torch.tensor(url[i:i + batch], device=dev)
        logits = model(**enc)
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_one(seed: int, tr_texts, tr_y, va_texts, va_y, tok, dev, log,
              tr_url=None, va_url=None):
    """Fine-tune one seed. Returns the model at its best validation epoch.

    Passing `tr_url`/`va_url` trains the hybrid: identical schedule, loss,
    seeds and epoch selection, with arm F's 12 features concatenated at the
    head. Everything that could otherwise explain a difference is shared.
    """
    from transformers import AutoModel
    torch.manual_seed(seed)
    np.random.seed(seed)
    enc = AutoModel.from_pretrained(MODEL_ID)
    hybrid = tr_url is not None
    model = (HybridClassifier(enc, enc.config.hidden_size, tr_url.shape[1])
             if hybrid else MeanPooledClassifier(enc, enc.config.hidden_size)).to(dev)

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
            if hybrid:
                batch["url_features"] = torch.tensor(tr_url[idx], device=dev)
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
                if hybrid:
                    batch["url_features"] = torch.tensor(va_url[i:i + 64], device=dev)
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
    # Re-render the report from cached per-item probabilities. The tables and
    # the prose around them get edited far more often than the model gets
    # refitted, and a 19-minute refit to reword a paragraph is how reports
    # come to be hand-edited and drift from the script that claims to make
    # them.
    if "--render-only" in sys.argv[1:]:
        if not CACHE.exists():
            print(f"no cache at {CACHE}; run without --render-only first")
            return 1
        render(json.loads(CACHE.read_text()))
        return 0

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

    hybrid = "--hybrid" in sys.argv[1:]
    if hybrid:
        # Arm F's parser, because that is the one the phone runs.
        log("hybrid: arm F's 12 structural features concatenated RAW to the "
            "mean-pooled embedding and read by the linear head (late fusion, "
            "the analogue of FeatureUnion); dropout on the embedding half only")
        tr_url = url_matrix(tr_texts)
        va_url = url_matrix(va_texts)
        need_url = {k: url_matrix(v) for k, v in need.items()}
    else:
        tr_url = va_url = None
        need_url = {k: None for k in need}

    runs = []
    for seed in SEEDS:
        print(f"  seed {seed}...")
        model, best_epoch = train_one(seed, tr_texts, tr_y, va_texts, va_y, tok,
                                      dev, log, tr_url=tr_url, va_url=va_url)
        probs = {k: predict_proba(model, tok, v, dev, url=need_url[k]).tolist()
                 for k, v in need.items()}
        runs.append({"seed": seed, "best_epoch": best_epoch, "probs": probs})
        del model
        if dev.type == "mps":
            torch.mps.empty_cache()

    # Linear baselines over the same populations, for paired tests.
    lin = {}
    for name, pipe in (("C", armC), ("F", armF)):
        lin[name] = {k: pipe.predict_proba(v)[:, 1].tolist() for k, v in need.items()}

    # Merge rather than overwrite: the text-only arm and the hybrid are
    # trained in separate invocations and the report shows both.
    prev = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    key = "runs_hybrid" if hybrid else "runs"
    # Seeds already cached that this invocation did not retrain are kept; a
    # seed it DID retrain replaces its old entry rather than appearing twice.
    fresh = {r["seed"] for r in runs}
    merged = sorted([r for r in prev.get(key, []) if r["seed"] not in fresh] + runs,
                    key=lambda r: r["seed"])
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps({
        **prev,
        "model_id": MODEL_ID, "max_len": MAX_LEN, "lr": LR, "batch": BATCH,
        "seeds": sorted({r["seed"] for r in merged}), "threshold": THR,
        key: merged, "linear": lin,
        "counts": {k: len(v) for k, v in need.items()},
        "y_corpus": (c_te["label"] == POS).astype(int).tolist(),
        "val_rows": int(is_val.sum()), "val_groups": int(n_val),
        # Cumulative across invocations, because seeds are trained
        # incrementally. Retraining an existing seed adds time without adding
        # a seed, which overstates the per-seed cost slightly. `--render-only`
        # returns before this block, so re-rendering never double-counts.
        ("wall_min_hybrid" if hybrid else "wall_min"):
            round(prev.get("wall_min_hybrid" if hybrid else "wall_min", 0)
                  + (time.time() - t_start) / 60, 1),
        ("wall_seeds_hybrid" if hybrid else "wall_seeds"): len(merged),
    }))
    log(f"cached per-item probabilities -> {CACHE.relative_to(ROOT)}")
    log(f"total wall clock {(time.time() - t_start)/60:.1f} min")

    render(json.loads(CACHE.read_text()))
    return 0


def render(cache: dict) -> None:
    """Write reports/transformer.md from cached per-item probabilities."""
    runs, lin, counts = cache["runs"], cache["linear"], cache["counts"]
    hyb = cache.get("runs_hybrid", [])
    yc = np.array(cache["y_corpus"])
    RU = "adv::homoglyph prose + tld_swap .ru (mountable)"
    CO = "adv::homoglyph prose + tld_swap .co (mountable, blinds url block)"
    L: list[str] = []
    w = L.append

    def flag(p):
        return float((np.array(p) >= THR).mean())

    def f1_of(p):
        _, _, f1, _ = precision_recall_fscore_support(
            yc, (np.array(p) >= THR).astype(int), average="binary", zero_division=0)
        return f1

    def band(fn, which=None):
        """min-max across seeds, since one seed would have been luck."""
        v = [fn(r["probs"]) for r in (runs if which is None else which)]
        return min(v), max(v)

    def hband(fn):
        return band(fn, hyb)

    def n_of(v, key):
        """Rate -> message count, so seeds are compared as integers not floats."""
        return round(v * counts[key])

    f_co_v, c_co_v = flag(lin["F"][CO]), flag(lin["C"][CO])
    POST_HOC = {45}            # added after the first three seeds were scored
    POST_HOC_MARK = " (post hoc)"

    def co_tally(group, ref):
        """(sig worse, n.s., sig better) under `.co`, by exact paired test."""
        rb, rv = np.array(ref) >= THR, flag(ref)
        sw = ns = sb = 0
        for r in group:
            v = flag(r["probs"][CO])
            _, _, p = mcnemar(rb, np.array(r["probs"][CO]) >= THR)
            if p >= 0.05:
                ns += 1
            elif v > rv:
                sb += 1
            else:
                sw += 1
        return sw, ns, sb

    def h3_branch(group):
        """H3's conjunction under `.co` - "beats arm C but loses to arm F" -
        counted two ways. The hypothesis as written sets no significance
        requirement, so the point-estimate count is the test it actually
        stated; the paired count is the stricter reading, reported because
        the looser one cannot distinguish a 0.7-point gap from noise."""
        pt = sig = 0
        for r in group:
            v = flag(r["probs"][CO])
            if v > c_co_v and v < f_co_v:
                pt += 1
            _, _, pc = mcnemar(np.array(lin["C"][CO]) >= THR,
                               np.array(r["probs"][CO]) >= THR)
            _, _, pf = mcnemar(np.array(lin["F"][CO]) >= THR,
                               np.array(r["probs"][CO]) >= THR)
            if pc < 0.05 and v > c_co_v and pf < 0.05 and v < f_co_v:
                sig += 1
        return pt, sig

    # Same-seed `.co` direction tally, computed up front because the summary
    # paragraph at the top of the report quotes it.
    same_seed = []
    for r in hyb:
        _base = next(x for x in runs if x["seed"] == r["seed"])
        _nb, _nc, _pv = mcnemar(np.array(_base["probs"][CO]) >= THR,
                                np.array(r["probs"][CO]) >= THR)
        same_seed.append({"seed": r["seed"], "text": flag(_base["probs"][CO]),
                          "hyb": flag(r["probs"][CO]), "nb": _nb, "nc": _nc,
                          "p": _pv})
    n_help = sum(1 for s in same_seed if s["p"] < 0.05 and s["hyb"] > s["text"])
    n_hurt = sum(1 for s in same_seed if s["p"] < 0.05 and s["hyb"] < s["text"])

    w("# Does a fine-tuned transformer beat the shipped linear model?\n")
    w("_Generated by `scripts/transformer_compare.py`._\n")
    _t_sp = band(lambda p: flag(p[CO]))
    w("**Short answer: it is better at the parts that already worked and *not")
    w("reliably* better at the two that decide what ships.** Under the `.co`")
    # Subtract the values as the tables PRINT them, so a reader checking the
    # arithmetic against the table gets the same answer.
    _r1 = lambda x: float(f"{100*x:.1f}")
    w(f"composite one seed of {len(runs)} beats arm F by {_r1(_t_sp[1]) - _r1(f_co_v):.1f} points and another")
    w(f"loses to it by {_r1(f_co_v) - _r1(_t_sp[0]):.1f}, from the same recipe and the same data.")
    if hyb:
        w("Handing the model arm F's own 12 features does not steady that -")
        w(f"it significantly helps on {n_help} of {len(same_seed)} seeds and significantly hurts")
        w(f"on {n_hurt}. **Arm F stays:** one deterministic fit, sitting inside both")
        w("transformer bands, at 1/22 the size.\n")
    else:
        w("**Arm F stays.**\n")
    w("The repo ships TF-IDF plus logistic regression and had never produced")
    w("evidence that this was the right architecture. MiniLM-L6 is fine-tuned")
    w("here on **arm F's exact training split** - asserted, not assumed: the")
    w("script refits arm F and aborts unless it reproduces its published row in")
    w("`reports/retrain.md` to three decimals - and scored on the same five test")
    w("sets and the same ten adversarial operators, at the same 0.50 threshold.\n")
    w("Every configuration choice and hypotheses 1-3 were fixed before any")
    w("number existed, and git dates them to the commit before the one that")
    if hyb:
        w("added these tables; hypotheses 4 and 5 were fixed before the hybrid")
        w("was run, but after the text-only numbers existed, and H4 quotes them.")
    else:
        w("added these tables.")
    w("No hyperparameter search was run, the epoch was chosen on a grouped")
    w("validation slice")
    w(f"({cache['val_rows']:,} rows / {cache['val_groups']:,} groups) carved from the training split")
    w(f"alone, and all {len(runs)} seeds are reported. One carve-out: seed 45 was added")
    w("*after* the first three were scored, for a reason the docstring records,")
    w(f"so it is post hoc. Every table row and every conclusion that rests on it")
    w(f"carries a `{POST_HOC_MARK.strip()}` mark.\n")

    w("## The arms\n")
    w("| | input | parameters | artifact |")
    w("|---|---|---:|---|")
    w("| arm C | text | 34,148 tfidf features | 1.36 MB JSON |")
    w("| **arm F (ships)** | text + 12 structural URL features | 34,160 | 2.07 MB JSON |")
    w("| transformer | text | 22.7 M | 45.2 MB Core ML fp16 |")
    w("")
    w("Size is the only part of the cost question this report answers, and it")
    w("answers it plainly: **45.2 MB against 2.07 MB** is a 22x increase for a")
    w("Message Filter extension that gets a short-lived process with a tighter")
    w("memory limit than the app, and that headroom has never been measured. The")
    w("day-1 smoke test recorded p50 0.82 ms per message **on the dev Mac, not an")
    w("iPhone**. No latency harness was built here: the README already records")
    w("that per-message cost on device cannot be quoted finer than 1-2 ms on a")
    w("Debug build, and a better one would measure app overhead rather than")
    w("detection quality.\n")

    w("## Results\n")
    cols = [("corpus F1", lambda p: f1_of(p["corpus"]), "{:.3f}"),
            ("benign FP", lambda p: flag(p["private"]), "{:.1%}"),
            ("AU-58 FP", lambda p: flag(p["au"]), "{:.1%}"),
            ("NC State", lambda p: flag(p["ncsu"]), "{:.1%}"),
            ("AU phishing", lambda p: flag(p["au_phish"]), "{:.1%}"),
            ("adv clean", lambda p: flag(p["adv_clean"]), "{:.1%}"),
            ("prose+.ru", lambda p: flag(p[RU]), "{:.1%}"),
            ("prose+.co", lambda p: flag(p[CO]), "{:.1%}")]
    w("| arm | " + " | ".join(c[0] for c in cols) + " |")
    w("|---|" + "---:|" * len(cols))
    for name in ("C", "F"):
        row = [f.format(fn(lin[name])) for _, fn, f in cols]
        w(f"| {'**F (ships)**' if name == 'F' else 'C'} | " + " | ".join(row) + " |")
    for r in runs:
        row = [f.format(fn(r["probs"])) for _, fn, f in cols]
        w(f"| transformer, seed {r['seed']}{POST_HOC_MARK if r['seed'] in POST_HOC else ''} | "
          + " | ".join(row) + " |")
    for r in hyb:
        row = [f.format(fn(r["probs"])) for _, fn, f in cols]
        w(f"| + URL features, seed {r['seed']}{POST_HOC_MARK if r['seed'] in POST_HOC else ''} | "
          + " | ".join(row) + " |")
    w("")
    w("Epoch chosen by validation loss: "
      + ", ".join(f"seed {r['seed']} -> {r['best_epoch']}" for r in runs)
      + f". Wall clock {cache['wall_min']} min for {cache.get('wall_seeds', 3)} "
      + "seeds on an M-series GPU (MPS)"
      + (f", and {cache['wall_min_hybrid']} min for {cache.get('wall_seeds_hybrid', 3)} "
         "hybrid seeds." if hyb else ".") + "\n")
    au_lo, au_hi = band(lambda p: flag(p["au"]))
    f_au = flag(lin["F"]["au"])
    _tie = ("beats" if n_of(au_lo, "au") < n_of(f_au, "au")
            else "ties" if n_of(au_lo, "au") == n_of(f_au, "au") else "loses to")
    w(f"**Read the seed spread before anything else.** AU-58 false positives range")
    w(f"{au_lo:.1%} to {au_hi:.1%} across {len(runs)} seeds - {n_of(au_lo, 'au')} to")
    w(f"{n_of(au_hi, 'au')} of {counts['au']} messages - and the `.co` composite ranges")
    w(f"{_t_sp[0]:.1%} to {_t_sp[1]:.1%}, a {100*(_t_sp[1]-_t_sp[0]):.1f}-point swing that straddles arm F.")
    w(f"One seed would have reported either \"{_tie} the shipped model\" or")
    w(f"\"{100*(au_hi-f_au):.0f} points worse\" on the first axis, and either \"significantly")
    w("worse than arm F\" or \"significantly better\" on the second, depending on")
    w(f"luck alone. That spread is the main finding of this report.\n")

    w("## Hypothesis 1: English pretraining does NOT fix the Australian false positives\n")
    w("This was the axis a pretrained model could plausibly move.")
    w("`reports/au_precision.md` traced arm C's 48.3% not to model capacity but")
    w("to the *provenance* of the benign class - its acquitting vocabulary is")
    w("Indian because 70.1% of the received SMS are - and an encoder pretrained")
    w("on the English web is the one intervention that might supply what the")
    w("corpus never did. The bar was set in advance at 6-of-6 one-way discordant,")
    w("p ~= 0.03.\n")
    _au_n = [n_of(flag(r["probs"]["au"]), "au") for r in runs]
    _f_au_n = n_of(f_au, "au")
    _worse = sum(1 for v in _au_n if v > _f_au_n)
    _tied = sum(1 for v in _au_n if v == _f_au_n)
    _better = sum(1 for v in _au_n if v < _f_au_n)
    # The bar fixed in advance: 6-of-6 one-way discordant, whose exact
    # two-sided p is 2 * 0.5**6 = 0.03125. Checked against BOTH comparators,
    # because the hypothesis names arm F's 34.5% and the prose that followed
    # it applied the bar to arm C.
    _barF = _barC = 0
    _bestC = 1.0
    for r in runs:
        _nb, _nc, _pv = mcnemar(~(np.array(lin["F"]["au"]) >= THR),
                                ~(np.array(r["probs"]["au"]) >= THR))
        if _pv <= 0.03125 and _nc > _nb:
            _barF += 1
        _nb, _nc, _pv = mcnemar(~(np.array(lin["C"]["au"]) >= THR),
                                ~(np.array(r["probs"]["au"]) >= THR))
        if _nc > _nb:
            _bestC = min(_bestC, _pv)
        if _pv <= 0.03125 and _nc > _nb:
            _barC += 1
    w(f"The transformer lands at {au_lo:.1%}-{au_hi:.1%} against arm F's {f_au:.1%}: {_worse} seeds")
    w(f"*worse*, {_tied} tied, {'none' if _better == 0 else _better} better. Against arm C's {flag(lin['C']['au']):.1%} every")
    w("seed improves the point estimate, but the bar stated in advance - 6-of-6")
    w("one-way discordant, p ~= 0.03 - is cleared by none of them:")
    w(f"{_barF} of {len(runs)} seeds against arm F, which is the arm the hypothesis names, and")
    w(f"{_barC} of {len(runs)} against arm C, whose best seed reaches p = {_bestC:.3g} and does not")
    w("clear 0.03125 either.\n")
    w("**Correction.** The three-seed version of this report said one seed")
    w("cleared the pre-stated bar. That was wrong on both comparators, and it")
    w("was wrong before seed 45 existed; seed 45 only made it easier to see.")
    w("Arm F gets further on this axis with 12 hand-written features and 2 MB.\n")
    w("So the encoder having read the English web does not make it acquit")
    w("Australian institutions. That points at the fine-tuning distribution")
    w("rather than at what the encoder knows, and it means this problem is still")
    w("open: `reports/au_precision.md`'s conclusion survives a 22.7M-parameter")
    w("attempt to refute it.\n")

    w("## Hypothesis 2: held-out AU phishing recall settles nothing, as predicted\n")
    ap_lo, ap_hi = band(lambda p: flag(p["au_phish"]))
    w(f"The transformer scores {ap_lo:.1%}-{ap_hi:.1%} here against arm F's")
    _n100 = sum(1 for r in runs if flag(r["probs"]["au_phish"]) >= 0.9999)
    w(f"{flag(lin['F']['au_phish']):.1%}, and {_n100} of {len(runs)} seeds reach 100%. **That is not a finding and")
    w("is not this report's headline.** Arm F already catches 182 of 184, so the")
    w("most a competitor can gain is 2 campaigns; the paired tests below give")
    w("p = 0.5. The hypothesis said in advance that this set can only detect")
    w("*harm* here, and no harm appeared.\n")

    w("## Hypothesis 3: structure carries the robustness, not model class\n")
    co_lo, co_hi = band(lambda p: flag(p[CO]))
    w(f"Under the `.co` composite - prose homoglyphing plus the TLD swap that")
    w("blinds a TLD-list parser - the transformer holds")
    w(f"{co_lo:.1%}-{co_hi:.1%} against arm F's {flag(lin['F'][CO]):.1%} and arm C's")
    _sw, _ns, _sb = co_tally(runs, lin["F"][CO])
    w(f"{c_co_v:.1%}. Paired against arm F: {_sw} seed{'' if _sw == 1 else 's'} significantly worse,")
    w(f"{_ns} indistinguishable, {_sb} significantly **better**.\n")
    _pt, _sig = h3_branch(runs)
    w("**This hypothesis's published conclusion is withdrawn.** H3 named a")
    w("conjunction - beat arm C *and* lose to arm F - and said that pattern")
    w("would show the robustness comes from reading the host structurally")
    w("rather than from model class. It fails on both readings of the test:\n")
    w(f"- **As written, on point estimates**, {_pt} of {len(runs)} seeds satisfy it. Seed 45")
    w(f"  (post hoc) is the one that does not: at {_t_sp[1]:.1%} it beats arm F rather")
    w("  than losing to it. This is the reading the three-seed report used, and")
    w("  it is the sense in which a fourth seed withdrew the conclusion.")
    w(f"- **On the paired tests**, {_sig} of {len(runs)} seeds satisfy it - and that was already")
    w("  true of the first three. Seed 42 is not significantly better than arm")
    w("  C (p = 0.634), and seeds 43 and 44 are not significantly worse than")
    w("  arm F (p = 0.395, 0.246). On this reading the conclusion was never")
    w("  established, and seed 45 only made that visible.\n")
    w(f"Underneath both readings is arithmetic: the seed spread on this axis is")
    w(f"{100*(_t_sp[1]-_t_sp[0]):.1f} points, while the arm-F-to-arm-C gap it was being used to")
    w(f"explain is {100*(f_co_v-c_co_v):.1f}. **The noise is wider than the effect.** Three seeds")
    w("hid that on point estimates because all three happened to land between")
    w("the two linear arms.\n")
    w("The structural reading is still the one the evidence elsewhere supports -")
    w("`reports/adversarial.md` shows arm F's advantage here comes from parsing")
    w("the authority, and a transformer reading the same text has no")
    w("`brand_mismatch` and no `nonstandard_tld`. But *this* experiment does not")
    w("establish it, and the three-seed report said it did.\n")

    w("## Where the transformer genuinely wins\n")
    w(f"Corpus holdout F1 {band(lambda p: f1_of(p['corpus']))[0]:.3f}-{band(lambda p: f1_of(p['corpus']))[1]:.3f} against arm F's")
    w(f"{f1_of(lin['F']['corpus']):.3f}; NC State holdout recall")
    w(f"{band(lambda p: flag(p['ncsu']))[0]:.1%}-{band(lambda p: flag(p['ncsu']))[1]:.1%} against {flag(lin['F']['ncsu']):.1%}; clean")
    w(f"adversarial recall {band(lambda p: flag(p['adv_clean']))[0]:.1%}-{band(lambda p: flag(p['adv_clean']))[1]:.1%} against {flag(lin['F']['adv_clean']):.1%}.")
    w("Those are real and consistent across seeds.\n")
    w("They are also the axes that were already adequate. The corpus holdout is")
    w("legacy 2012-era UCI/Mendeley spam, and it is worth checking that the F1")
    w("is not memorisation: 0 of its 1,861 rows sit above 0.8 char-3-5-gram")
    w("cosine to any training row and 0.8% above 0.7, so the grouped split held")
    w("and the gain is real. It is just a gain on the least decision-relevant")
    w("test set in the suite.\n")

    if hyb:
        w("## Hypotheses 4 and 5: giving the transformer arm F's own features\n")
        co_h = hband(lambda p: flag(p[CO]))
        au_h = hband(lambda p: flag(p["au"]))
        f_co, f_au2 = flag(lin["F"][CO]), flag(lin["F"]["au"])
        w("Hypothesis 3 *predicted* that the transformer loses under the `.co`")
        w("composite because it lacks `brand_mismatch` and `nonstandard_tld`,")
        w("not because of model class. The hybrid was built to test that")
        w("prediction, and was run before seed 45 withdrew it - so what follows")
        w("tests a premise that no longer holds. It is reported anyway, because")
        w("what it found is the same seed instability. The design: the same 12 features,")
        w("from the same parser, concatenated raw and read by the same linear")
        w("head - late fusion, the analogue of arm F's `FeatureUnion`. Same")
        w("split, schedule, loss, epoch budget and seeds as the text-only run.\n")
        _ha = sum(1 for r in hyb if flag(r["probs"][CO]) > f_co)
        _hsw, _hns, _hsb = co_tally(hyb, lin["F"][CO])
        w(f"**H4 - the `.co` composite. The question turns out to be malformed.**")
        w(f"The hybrid holds {co_h[0]:.1%} to {co_h[1]:.1%} against arm F's")
        w(f"{f_co:.1%}: {_ha} of {len(hyb)} seeds above it, {len(hyb)-_ha} below. The text-only transformer")
        w(f"holds {_t_sp[0]:.1%} to {_t_sp[1]:.1%}. Both bands contain arm F, and the two spreads")
        w(f"are {100*(co_h[1]-co_h[0]):.1f} and {100*(_t_sp[1]-_t_sp[0]):.1f} points against a {100*(f_co-c_co_v):.1f}-point target, so neither")
        w("\"recovers\" nor \"fails to recover\" names anything measurable here.")
        w("Paired against arm F:")
        pf = []
        for r in hyb:
            bl, tr = np.array(lin["F"][CO]) >= THR, np.array(r["probs"][CO]) >= THR
            pf.append(mcnemar(bl, tr)[2])
        w("p = " + ", ".join(f"{x:.3g}" for x in pf)
          + f" - {_hsw} significantly worse than arm F, {_hns} indistinguishable, "
          + f"{_hsb} significantly better.\n")
        w("The sharpest number is the same-seed comparison against the text-only")
        w("model, which isolates the features and nothing else:\n")
        w("| seed | text only | + URL features | discordant | only text | only hybrid | exact p |")
        w("|---|---:|---:|---:|---:|---:|---:|")
        for s in same_seed:
            w(f"| {s['seed']}{POST_HOC_MARK if s['seed'] in POST_HOC else ''} | {s['text']:.1%} | {s['hyb']:.1%} | "
              f"{s['nb']+s['nc']} | {s['nb']} | {s['nc']} | {s['p']:.3g} |")
        w("")
        w("**The same information, fused the same way, moves the model in")
        w(f"opposite directions depending on the seed** - significantly better on")
        w(f"{n_help} of {len(same_seed)} seeds and significantly worse on {n_hurt}"
          + (f", with {len(same_seed) - n_help - n_hurt} indistinguishable"
             if len(same_seed) - n_help - n_hurt else "") + ". That is the more")
        w("interesting branch H4 named: the transformer having arm F's")
        w("information is not the same as it using that information the way arm")
        w("F does.\n")
        w(f"**H5 - Australian false positives. No new win, and the decision rule")
        _h_au_n = [n_of(flag(r["probs"]["au"]), "au") for r in hyb]
        _f2n = n_of(f_au2, "au")
        _hw = sum(1 for v in _h_au_n if v > _f2n)
        _hb = sum(1 for v in _h_au_n if v < _f2n)
        _dm = sorted(abs(v - _f2n) for v in _h_au_n)
        w(f"says so.** The hybrid lands at {au_h[0]:.1%}-{au_h[1]:.1%} against arm F's {f_au2:.1%}:")
        w(f"{_hw} of {len(hyb)} seeds worse, {_hb} better. The best of them, {au_h[0]:.1%} or")
        w(f"{min(_h_au_n)} of {counts['au']}, is the lowest AU-58 rate of any arm *in this report*")
        w("- arm B reaches 6.9% and arm E 22.4% in `reports/retrain.md`, at costs")
        w("that took both out of contention - and the rule fixed in advance says")
        w("it is still not a result.")
        w("That rule: a difference under 5.2 points is not interpretable, 5.2")
        w("being the text-only transformer's own seed spread on this axis.")
        # Signed, because the hybrid band straddles arm F: taking absolute
        # distances here printed "3.4 to 3.4" and hid the direction.
        _sd = sorted(v - _f2n for v in _h_au_n)
        _pt = sorted(100*(flag(r["probs"]["au"]) - f_au2) for r in hyb)
        w(f"This runs from {abs(_pt[0]):.1f} points better to {_pt[-1]:.1f} worse, or {abs(_sd[0])} "
          f"message{'' if abs(_sd[0]) == 1 else 's'} better to {_sd[-1]} worse, of {counts['au']}.")
        w(f"The threshold does not move: across all {len(runs)} text-only seeds the spread")
        w(f"is still exactly {100*(au_hi-au_lo):.1f} points. Recomputing a threshold after seeing a")
        w("seed is how a null becomes a result, so it is not done here.")
        w("Paired against arm F: p = "
          + ", ".join(f"{mcnemar(~(np.array(lin['F']['au']) >= THR), ~(np.array(r['probs']['au']) >= THR))[2]:.3g}" for r in hyb)
          + ". Nothing here.\n")
        bfp = hband(lambda p: flag(p["private"]))
        w(f"One candidate that looked real at three seeds: held-out benign false")
        w(f"positives at {bfp[0]:.1%}-{bfp[1]:.1%}")
        _pb = [(r["seed"],) + mcnemar(~(np.array(lin["F"]["private"]) >= THR),
                                      ~(np.array(r["probs"]["private"]) >= THR))
               for r in hyb]
        _sig = [x for x in _pb if x[3] < 0.05]
        _rev = [x for x in _pb if x[1] > x[2]]
        w(f"against arm F's {flag(lin['F']['private']):.1%}. **It did not replicate.** Paired,")
        w(f"{len(_sig)} of {len(hyb)} seeds reaches significance"
          + (f" (seed {_sig[0][0]}, p = {_sig[0][3]:.3g}, {_sig[0][2]} messages recovered"
             f" against {_sig[0][1]} lost)" if len(_sig) == 1 else "")
          + (f", and seed {_rev[-1][0]} reverses the sign entirely"
             f" ({_rev[-1][2]} recovered against {_rev[-1][1]} lost, p = {_rev[-1][3]:.3g})"
             if _rev else "") + ".")
        w(f"One significant seed in {len(hyb)} with another pointing the other way is not")
        w("a lead. It is the same spread as everything else in this report.\n")

        w("### A mechanism I proposed and then had to drop\n")
        w("The obvious explanation for H4 is that the transformer memorises the")
        w("training set through its text pathway - its best-epoch training loss")
        w("is 0.0013 to 0.0037 - so no gradient pressure ever forces the head to")
        w("lean on 12 cheap features, and whether it happens to is a seed")
        w("lottery. **Measured, that does not distinguish the two models.** Arm F")
        w("fits its own training set to 99.86% accuracy (log loss 0.0464), and")
        w("zeroing its 12 url weights only drops that to 98.96% - so arm F does")
        w("not need the url block to fit its training data either.\n")
        w("So the difference lives in generalisation, not in training pressure,")
        w("and this report does not have a verified mechanism for it. The")
        w("replacement offered in the three-seed version - arm F gives each")
        w("feature one global weight that transfers unchanged to a perturbed")
        w("input, where the hybrid's head reads those features alongside a")
        w("384-dimensional embedding that itself moves under perturbation - **is")
        w("undercut by seed 45.** That story is about the *features* being read")
        w("beside a moving embedding, but the text-only model, which has no")
        w(f"features at all, swings {100*(_t_sp[1]-_t_sp[0]):.1f} points on the same axis. Whatever")
        w("moves under reseeding is not specific to the fused features.\n")

    w("## The paired tests, against the bars set in advance\n")
    w("Exact two-sided McNemar on discordant pairs. For the false-positive set,")
    w("\"correct\" is *not* flagging.\n")
    for key_, label in ((("au"), "AU-58 false positives (hypothesis 1)"),
                        ("au_phish", "AU phishing recall (hypothesis 2)"),
                        (CO, "the `.co` composite (hypothesis 3)")):
        n_ = counts["adv_clean"] if key_.startswith("adv::") else counts[key_]
        w(f"**{label}**, n = {n_}\n")
        w("| comparison | discordant | only the linear arm | only the transformer | exact p |")
        w("|---|---:|---:|---:|---:|")
        for base in ("C", "F"):
            bl = np.array(lin[base][key_]) >= THR
            for tag, group in (("transformer", runs), ("hybrid", hyb)):
                for r in group:
                    tr = np.array(r["probs"][key_]) >= THR
                    a, b = (~bl, ~tr) if key_ == "au" else (bl, tr)
                    nb, nc, p = mcnemar(a, b)
                    w(f"| arm {base} vs {tag} seed {r['seed']}"
                      f"{POST_HOC_MARK if r['seed'] in POST_HOC else ''} | "
                      f"{nb+nc} | {nb} | {nc} | {p:.3g} |")
        w("")

    w("## What this does not test\n")
    w("- **Why both arms swing about 9 points on the composites.** This is the")
    w("  one that matters and it is unexplained. The mechanism tested was")
    w("  refuted, the replacement is undercut above, and seed 45 - run")
    w(f"  specifically to settle it - moved the text-only model instead. {len(runs)}")
    w("  seeds locate the variance without explaining it, and cannot")
    w("  separate a rare bad fit from a frequent one; that needs a seed count")
    w("  this project has no budget for, not one more run.")
    w("- **Extension-process memory.** 45.2 MB in a short-lived process with a")
    w("  tighter limit than the app is the question that would actually block")
    w("  deployment, and it is unmeasured.")
    w("- **Paraphrase robustness.** Still open for every arm; the only")
    w("  paraphrase evidence available is Mendeley's thesaurus augmentation,")
    w("  which is how that dataset was built rather than how attackers behave.")
    w("- **Larger encoders, longer training, or any tuning at all.** A search")
    w("  would probably buy a point or two, and would also make this a tuned")
    w("  model against two untuned ones. Arm C and arm F got one fit each.")
    w("")

    OUT.write_text("\n".join(L) + "\n")
    print(f"  wrote {OUT}")


if __name__ == "__main__":
    raise SystemExit(main())
