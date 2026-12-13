import numpy as np
import pandas as pd

from evos_ml.data_processing.sessions import AsOfView, publisher_profile
from evos_ml.training import multi_horizon as mh


def sessions(count=900, seed=1):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        np.sort(rng.uniform(0, 12 * 86400, count)).round(), unit="s"
    )
    end = start + pd.to_timedelta(rng.uniform(600, 4 * 3600, count).round(), unit="s")
    return pd.DataFrame(
        {
            "Connection_Time": start,
            "Disconnection_Time": end,
            "Charged_Energy": rng.uniform(5, 60, count),
        }
    )


INDEX = pd.date_range("2024-01-01", periods=12 * 96, freq="15min")


def test_fast_windows_equal_the_history_a_client_would_see():
    view = AsOfView(sessions(), INDEX)
    fast = view.windows(mh.LAGS, mh.MEANS)
    for slot in INDEX[[700, 850, 1100]]:
        direct = mh.windows(view.history(slot, mh.HISTORY))
        for name, values in fast.items():
            assert np.isclose(values[slot], direct[name].iloc[-1]), (name, slot)


def test_history_ignores_how_connected_cars_finish():
    data = sessions()
    slot = INDEX[800]
    issue = slot + mh.INTERVAL
    changed = data.copy()
    connected = (changed.Connection_Time < issue) & (changed.Disconnection_Time > issue)
    changed.loc[connected, "Disconnection_Time"] += pd.Timedelta(hours=5)
    changed.loc[connected, "Charged_Energy"] *= 3
    changed.loc[changed.Connection_Time >= issue, "Charged_Energy"] *= 3
    before = AsOfView(data, INDEX).history(slot, mh.HISTORY)
    after = AsOfView(changed, INDEX).history(slot, mh.HISTORY)
    assert connected.any()
    # Settled slots (23 h or older) come from the final record by design.
    pd.testing.assert_series_equal(before.iloc[-92:], after.iloc[-92:])


def test_publisher_rule_books_a_chunk_to_the_slot_it_starts_in():
    one = pd.DataFrame(
        {
            "Connection_Time": [pd.Timestamp("2024-01-01 00:10")],
            "Disconnection_Time": [pd.Timestamp("2024-01-01 00:40")],
            "Charged_Energy": [10.0],
        }
    )
    profile = publisher_profile(one, INDEX[:4])
    assert list(profile) == [20.0, 20.0, 0.0, 0.0]
