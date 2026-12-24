"""Load the frozen attributed snapshot after byte-level integrity verification."""

import hashlib
import io
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_official():
    raw = (ROOT / "data/official_fx.csv").read_bytes()
    manifest = json.loads(
        (ROOT / "data/official_fx_manifest.json").read_text(encoding="utf-8")
    )
    if hashlib.sha256(raw).hexdigest() != manifest["file_sha256"]:
        raise ValueError("Official snapshot checksum mismatch")
    frame = pd.read_csv(io.BytesIO(raw))
    frame.attrs["source_manifest"] = manifest
    return frame


def verified_manifest(frame, price_col):
    """Check the analyzed series against the pinned file, including filtered views."""
    if "source_manifest" not in frame.attrs or price_col != "Close":
        return None
    if not {"Date", "Symbol"}.issubset(frame.columns):
        return None
    official = load_official()
    series = official[official.Symbol == frame.Symbol.iloc[0]].set_index("Date").Close
    dates = frame.Date
    if dates.dt.tz is not None or not dates.equals(dates.dt.normalize()):
        return None
    expected = series.reindex(dates.dt.strftime("%Y-%m-%d"))
    if (expected.to_numpy() == frame.Close.to_numpy()).all():
        return official.attrs["source_manifest"]
    return None
