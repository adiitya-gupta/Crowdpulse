"""If any feature on row k changes when we corrupt data from after bar k
closed, the pipeline is peeking at the future. This test corrupts the
future and checks that nothing in the past moves."""
import numpy as np
import pandas as pd

from crowdpulse import demo
from crowdpulse.align import aggregate_news, aggregate_posts, assign_to_bars
from crowdpulse.config import load_settings
from crowdpulse.features import ALL_FEATURES, build_panel
from crowdpulse.news import finalize_news
from crowdpulse.sentiment import score_news, score_posts

S = load_settings()
NOW = pd.Timestamp("2026-11-27T09:00:00Z")
SINCE = NOW - pd.Timedelta(days=S["lookback_days"])


def _panel(hourly, index_bars, posts, news, tmp):
    placed, _ = assign_to_bars(posts, hourly, "created_at")
    news_placed, _ = assign_to_bars(news, hourly, "published_at")
    return build_panel(hourly, index_bars, aggregate_posts(placed), aggregate_news(news_placed), S, SINCE)


def test_corrupting_the_future_leaves_the_past_untouched(tmp_path):
    hourly, index_bars, _, posts, news = demo.generate(S, NOW, seed=5)
    posts = score_posts(posts, S, tmp_path)
    news = score_news(finalize_news(news), S, tmp_path)
    base = _panel(hourly, index_bars, posts, news, tmp_path)

    cut = base["bar_end"].sort_values().iloc[len(base) // 2]
    rng = np.random.default_rng(0)

    h2 = hourly.copy()
    fut = h2["bar_end"] > cut
    for c in ["open", "high", "low", "close"]:
        h2.loc[fut, c] *= rng.uniform(0.5, 1.5, fut.sum())
    h2.loc[fut, "volume"] *= 50
    ib2 = index_bars.copy()
    ib2.loc[ib2["bar_end"] > cut, "close"] *= 3
    p2 = posts.copy()
    late = p2["created_at"] >= cut
    p2.loc[late, "sentiment"] = -p2.loc[late, "sentiment"]
    p2.loc[late, "sent_label"] = "bearish"
    p2 = pd.concat([p2, p2[late]], ignore_index=True)      # and double the future chatter
    n2 = news.copy()
    n2.loc[pd.to_datetime(n2["published_at"]) >= cut, "sentiment"] = 1.0

    after = _panel(h2, ib2, p2, n2, tmp_path)
    key = ["ticker", "bar_end"]
    past_a = base[base["bar_end"] <= cut].set_index(key)[ALL_FEATURES].sort_index()
    past_b = after[after["bar_end"] <= cut].set_index(key)[ALL_FEATURES].sort_index()
    assert len(past_a) > 100
    pd.testing.assert_frame_equal(past_a, past_b, check_exact=False, rtol=1e-9)
