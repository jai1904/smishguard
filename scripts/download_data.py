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
NCSU_BASE = "https://raw.githubusercontent.com/wspr-ncsu/sms-phishing/main"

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
    """UCI SMS Spam Collection. 5,574 UK/Singapore messages, ham + spam.

    Almeida, T. A. and Gomez Hidalgo, J. M., UCI Machine Learning Repository,
    doi:10.24432/C5CC84. Licence CC BY 4.0, verified 2026-12-14 from the
    dataset's landing page; the `/api/dataset?id=228` payload carries no
    licence field, so the page is the authority for this one. UCI records it
    collected 2011 (paper: Almeida, Gomez Hidalgo & Yamakami, ACM DocEng 2011)
    and donated 2012-06-21, which is the year prose elsewhere in this repo
    uses for it.
    """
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
    """Mendeley balanced spam/smishing set (2025). PARTLY LLM-GENERATED - see README.

    Munoz, M. and Islam, M. (2025), "A Balanced Dataset for Spam and Smishing
    Detection using Large Language Models (LLMs)", Mendeley Data V1,
    doi:10.17632/vmg875v4xs.1. Licence CC BY 4.0, verified 2026-12-14 from
    `data.mendeley.com/public-api/datasets/vmg875v4xs` -> data_licence.
    Re-check with that URL rather than by eye; the landing page does not
    render the licence where a reader expects it.

    It is a DERIVATIVE: its own description cites Mishra, S. and Soni, D.
    (2022), doi:10.17632/f45bkkt8pr.1 (also CC BY 4.0) as the LLM's training
    data, and 46.4% of its unique texts are UCI verbatim. CC BY's third-party
    content clause therefore applies and resolves only because every upstream
    layer is CC BY 4.0 too. See README, "Data sources and licences".
    """
    print("[mendeley] Balanced spam/smishing (10,191 rows)")
    out = RAW / "mendeley"
    fetch(MENDELEY_CSV, out / "Dataset_10191.csv")


def get_ncsu() -> None:
    """NC State SMS gateway phishing release. MIT licensed, verified
    2026-12-14 from the GitHub licence endpoint; as of that date every corpus
    here has verified terms, this one MIT and the other three CC BY 4.0.
    Backs Nahapetyan et al., "On SMS Phishing Tactics and Infrastructure",
    IEEE S&P 2024.

    NOTE: the published CSV header names 6 columns but every row has 7 fields.
    Read it with an explicit schema or every column shifts. See
    scripts/audit_ncsu.py. The file also carries recipient phone numbers,
    which that script drops on load and never stores.
    """
    print("[ncsu] SMS gateway phishing, IEEE S&P 2024 (MIT)")
    out = RAW / "ncsu"
    fetch(f"{NCSU_BASE}/LICENSE", out / "LICENSE")
    fetch(f"{NCSU_BASE}/phishing_messages.csv", out / "phishing_messages.csv")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    for fn in (get_uci, get_mendeley, get_ncsu):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"  !! {fn.__name__} failed: {type(e).__name__}: {e}", file=sys.stderr)
    print("\nManual-action sources (not auto-fetchable as of 2026-12-12):")
    print("  - Smishtank (smishtank.com/dataset -> HTTP 404); contact authors of arXiv:2402.18430")
    print("  - IMC 2025 'Fishing for Smishing' (github.com/reportsmishing/Smish -> 404/private)")
    print("  Mirrors of both exist in github.com/MarazMia/SMISH_DT, which carries")
    print("  NO licence and republishes other people's data. Deliberately not used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
