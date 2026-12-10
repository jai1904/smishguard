"""Fetch raw corpora into data/raw/<source>/. Never run anything from those dirs.

Sources are deliberately heterogeneous: that heterogeneity is the central
methodological problem this project has to confront (see README, "Leakage").
"""
from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
MENDELEY_CSV = (
    "https://data.mendeley.com/public-files/datasets/vmg875v4xs/files/"
    "f167b0a7-c411-45d4-9cbc-ee06c3b42753/file_downloaded"
)

UA = {"User-Agent": "smishguard-research/0.1 (academic dataset fetch)"}


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(url: str, dest: Path, timeout: int = 60) -> bytes:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        data = dest.read_bytes()
        print(f"  cached  {dest.name}  ({len(data):,} B, sha256={_sha256(data)[:12]})")
        return data
    r = requests.get(url, headers=UA, timeout=timeout)
    r.raise_for_status()
    dest.write_bytes(r.content)
    print(f"  fetched {dest.name}  ({len(r.content):,} B, sha256={_sha256(r.content)[:12]})")
    return r.content


def get_uci() -> None:
    """UCI SMS Spam Collection (2012). 5,574 UK/Singapore messages, ham + spam."""
    print("[uci] SMS Spam Collection")
    out = RAW / "uci"
    blob = fetch(UCI_URL, out / "sms_spam_collection.zip")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        print(f"  archive members: {names}")
        for n in names:
            if n.lower().endswith(("readme", ".txt")) or "SMSSpamCollection" in n:
                z.extract(n, out)
                print(f"  extracted {n}")


def get_mendeley() -> None:
    """Mendeley balanced spam/smishing set (2025). PARTLY LLM-GENERATED - see README."""
    print("[mendeley] Balanced spam/smishing (10,191 rows)")
    out = RAW / "mendeley"
    fetch(MENDELEY_CSV, out / "Dataset_10191.csv")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    for fn in (get_uci, get_mendeley):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"  !! {fn.__name__} failed: {type(e).__name__}: {e}", file=sys.stderr)
    print("\nManual-action sources (not auto-fetchable as of 2026-12-01):")
    print("  - Smishtank (smishtank.com/dataset -> HTTP 404); contact authors of arXiv:2402.18430")
    print("  - IMC 2025 'Fishing for Smishing' (github.com/reportsmishing/Smish -> 404/private)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
