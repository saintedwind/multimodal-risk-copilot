import numpy as np
import pytest

from src.data_sources import load_official
from src.time_series.preprocessor import prepare_prices


@pytest.mark.parametrize("column", ["Close", "Open", "High", "Low"])
def test_boolean_is_not_a_price(column):
    frame = load_official().head(8).copy()
    for key in ("Open", "High", "Low"):
        frame[key] = frame.Close
    frame[column] = frame[column].astype(object)
    frame.loc[2, column] = np.bool_(True)
    with pytest.raises(ValueError, match="Boolean"):
        prepare_prices(frame)


def test_all_true_does_not_turn_into_a_flat_price_series():
    with pytest.raises(ValueError, match="Boolean"):
        prepare_prices(load_official().head(8).assign(Close=True))
