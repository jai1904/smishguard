"""Check `score_shipped` against values taken from the Swift test suite.

If these drift, either the artifact was re-exported or the Python port of the
scorer disagrees with Analyzer.swift/LinearModel.swift.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from smishguard.shipped import oov_floor, score_shipped  # noqa: E402

# (text, p) pairs as reported by `swift test` in ios/SmishGuardCore.
KNOWN = [
    ("Linkt: You have an unpaid toll of $4.87. Avoid a $195 fine, pay now at "
     "linkt-au.pay-toll.com", 0.5026),
    ("hey running 10 late, grab us a table?", 0.1310),
    ("Your Commonwealth Bank NetCode is 442891. Never share this code.", 0.3702),
    ("Your Australia Post parcel is out for delivery today. Track it at "
     "auspost.com.au/track", 0.4417),
]


def test_matches_swift():
    got = score_shipped([t for t, _ in KNOWN])
    for (text, want), have in zip(KNOWN, got):
        assert abs(have - want) < 1e-3, f"{text[:40]!r}: want {want}, got {have:.4f}"


def test_oov_floor_is_the_intercept():
    # A message of pure gibberish has no in-vocabulary token, so it must land
    # exactly on the floor.
    assert abs(score_shipped(["zzqxj wkvbn pfhtd"])[0] - oov_floor()) < 1e-12


if __name__ == "__main__":
    test_matches_swift()
    test_oov_floor_is_the_intercept()
    print(f"ok - 4 known values match, OOV floor = {oov_floor():.4f}")
