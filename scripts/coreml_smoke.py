"""Day-1 de-risk: can the intended model actually reach Core ML on this machine?

Converts a MiniLM-sized sequence classifier (randomly initialised head - we are
testing the *conversion path*, not accuracy) and reports package size and
on-device latency. If this fails, the week-6 iOS plan needs rethinking now,
not in week 6.
"""
from __future__ import annotations

import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 64


def main() -> int:
    import coremltools as ct
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print(f"[1/5] loading {MODEL_ID} (max_len={MAX_LEN})")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=2, torchscript=True
    ).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      {n_params/1e6:.1f}M parameters")

    print("[2/5] tracing")
    enc = tok("Your parcel is held. Confirm at http://auspost-redelivery.example",
              return_tensors="pt", padding="max_length",
              truncation=True, max_length=MAX_LEN)
    ex = (enc["input_ids"], enc["attention_mask"])

    class Wrap(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask)[0]

    wrapped = Wrap(model).eval()
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, ex, strict=False)
    print("      traced OK")

    print("[3/5] converting to Core ML (ML Program, fp16)")
    t0 = time.perf_counter()
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="input_ids", shape=ex[0].shape, dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=ex[1].shape, dtype=np.int32),
        ],
        outputs=[ct.TensorType(name="logits")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )
    print(f"      converted in {time.perf_counter()-t0:.1f}s")

    print("[4/5] saving")
    MODELS.mkdir(exist_ok=True)
    out = MODELS / "smoke_minilm.mlpackage"
    if out.exists():
        shutil.rmtree(out)
    mlmodel.save(str(out))
    size_mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"      {out.name}  {size_mb:.1f} MB")

    print("[5/6] numerical parity: PyTorch vs Core ML")
    probes = [
        "Your parcel is held. Confirm at http://auspost-redelivery.example",
        "ok lar joking wif u oni",
        "URGENT! You have won a 1 week FREE membership. Call 09061701461 now",
        "Hey, running 10 min late, see you there",
        "ATO: you have an unpaid infringement. Pay now to avoid court action.",
    ]
    try:
        max_abs = 0.0
        for text in probes:
            e = tok(text, return_tensors="pt", padding="max_length",
                    truncation=True, max_length=MAX_LEN)
            with torch.no_grad():
                ref = wrapped(e["input_ids"], e["attention_mask"]).numpy()
            got = mlmodel.predict({
                "input_ids": e["input_ids"].numpy().astype(np.int32),
                "attention_mask": e["attention_mask"].numpy().astype(np.int32),
            })["logits"]
            max_abs = max(max_abs, float(np.abs(np.asarray(got).ravel() - ref.ravel()).max()))
        verdict = "OK" if max_abs < 1e-2 else "SUSPECT - investigate fp16 cast"
        print(f"      max |logit difference| over {len(probes)} inputs: {max_abs:.2e}  [{verdict}]")
    except Exception as e:  # noqa: BLE001
        print(f"      parity check unavailable: {type(e).__name__}: {e}")

    print("[6/6] latency (DEV MAC, not iPhone)")
    try:
        feed = {"input_ids": ex[0].numpy().astype(np.int32),
                "attention_mask": ex[1].numpy().astype(np.int32)}
        mlmodel.predict(feed)  # warm up
        times = []
        for _ in range(30):
            t = time.perf_counter(); mlmodel.predict(feed); times.append((time.perf_counter()-t)*1000)
        times.sort()
        print(f"      p50 {statistics.median(times):.2f} ms | "
              f"p95 {times[int(.95*len(times))-1]:.2f} ms | n=30")
        print("\nRESULT: converts and runs on this Mac. iPhone timing still pending.")
    except Exception as e:  # noqa: BLE001
        print(f"      predict failed: {type(e).__name__}: {e}")
        print("\nRESULT: converts; local predict unavailable in this environment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
