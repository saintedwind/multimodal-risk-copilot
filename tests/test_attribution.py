from src.app.service import analyze_prices
from src.data_sources import load_official


def test_changed_price_loses_official_attribution():
    frame = load_official().head(10).copy()
    frame.loc[0, "Close"] += 0.01
    report = analyze_prices(frame, n_paths=500)
    assert "source_manifest" not in report
    assert report["assumptions"]["provenance"].startswith("provided data")


def test_filtered_series_uses_original_manifest():
    data = load_official()
    frame = data[data.Symbol == "GBPUSD"].tail(20).copy()
    frame.attrs["source_manifest"] = {"release": "modified"}
    report = analyze_prices(frame, n_paths=500)
    assert report["source_manifest"]["release"] == "H.10"


def test_reassigned_dates_lose_official_attribution():
    frame = load_official().head(10).copy()
    frame.loc[0, "Date"] = "2015-01-01"
    assert "source_manifest" not in analyze_prices(frame, n_paths=500)
