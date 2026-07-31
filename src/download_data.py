"""Fetch the Diabetes 130-US Hospitals dataset and verify it before use.

Primary source is the UCI ML Repository, which serves the CSV without any
authentication. The Kaggle mirror is used only if UCI is unreachable; Kaggle's
public dataset endpoint also works anonymously, so no API key is required
either way.
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile

import pandas as pd

from config import EXPECTED_RAW_COLS, EXPECTED_RAW_ROWS, FALLBACK_URL, PRIMARY_URL, RAW_CSV

USER_AGENT = "Mozilla/5.0 (compatible; hospital-churn-ml/1.0)"
TIMEOUT = 180


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read()


def _from_uci() -> pd.DataFrame:
    print(f"  fetching {PRIMARY_URL}")
    return pd.read_csv(io.BytesIO(_get(PRIMARY_URL)), dtype=str,
                       keep_default_na=False, na_values=[])


def _from_kaggle() -> pd.DataFrame:
    print(f"  fetching {FALLBACK_URL}")
    archive = zipfile.ZipFile(io.BytesIO(_get(FALLBACK_URL)))
    name = next(n for n in archive.namelist() if n.endswith("diabetic_data.csv"))
    return pd.read_csv(archive.open(name), dtype=str,
                       keep_default_na=False, na_values=[])


def download() -> pd.DataFrame:
    if RAW_CSV.exists():
        print(f"[cached] {RAW_CSV}")
        return pd.read_csv(RAW_CSV, dtype=str, keep_default_na=False, na_values=[])

    for source in (_from_uci, _from_kaggle):
        try:
            frame = source()
            break
        except Exception as error:  # noqa: BLE001 - fall through to the mirror
            print(f"  source failed: {type(error).__name__}: {error}")
    else:
        raise RuntimeError("every data source failed; check the network connection")

    rows, cols = frame.shape
    if rows != EXPECTED_RAW_ROWS or cols != EXPECTED_RAW_COLS:
        raise ValueError(
            f"unexpected shape {frame.shape}; "
            f"expected ({EXPECTED_RAW_ROWS}, {EXPECTED_RAW_COLS}). "
            "The upstream dataset may have changed."
        )

    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RAW_CSV, index=False)
    print(f"[saved] {RAW_CSV}  shape={frame.shape}")
    return frame


def main() -> int:
    frame = download()
    print(f"\nRows: {len(frame):,}   Columns: {frame.shape[1]}")
    print(f"Target distribution ({'readmitted'}):")
    print(frame["readmitted"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
