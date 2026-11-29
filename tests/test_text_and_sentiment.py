import pytest

from crowdpulse.config import load_settings
from crowdpulse.sentiment.lexicon import score_text
from crowdpulse.text import TickerMatcher

S = load_settings()


@pytest.mark.parametrize("text,sign", [
    ("삼전 떡상 가즈아", 1),
    ("물렸다 손절해야 하나", -1),
    ("今日勁升 上車", 1),
    ("又插水 坐艇", -1),
    ("Tencent shares surge after earnings beat", 1),
    ("BYD plunges on price war fears", -1),
    ("점심 뭐 먹지", 0),
])
def test_basic_direction(text, sign):
    s, _ = score_text(text)
    assert (s > 0) - (s < 0) == sign


def test_negation_flips_korean_chinese_english():
    assert score_text("내일은 안 오른다")[0] < 0
    assert score_text("唔會跌")[0] > 0
    assert score_text("this is not bullish at all")[0] < 0


def test_longest_term_wins_and_is_counted_once():
    s_long, hits = score_text("創新高")
    assert hits == 1 and s_long > score_text("新高")[0]


def test_score_is_bounded():
    s, _ = score_text("떡상 " * 50)
    assert -1 < s < 1


def test_matcher_respects_exclusions_and_word_boundaries():
    m = TickerMatcher(S.exchanges["KR"].tickers)
    assert [t.symbol for t in m.match("카카오뱅크 실적 좋네")] == []
    assert [t.symbol for t in m.match("카카오뱅크 말고 카카오 본체")] == ["035720.KS"]
    assert [t.symbol for t in m.match("에코프로비엠 급등")] == []
    hk = TickerMatcher(S.exchanges["HK"].tickers)
    assert [t.symbol for t in hk.match("BYD price cuts again")] == ["1211.HK"]
    assert hk.match("BYDE is a different ticker") == []
    assert {t.symbol for t in hk.match("騰訊同阿里一齊升")} == {"0700.HK", "9988.HK"}


def test_llm_engine_parses_batches_and_caches(monkeypatch, tmp_path):
    import json
    import pandas as pd
    from crowdpulse.sentiment import engine_agreement, score_posts
    from crowdpulse.sentiment.llm import LLMScorer

    calls = []

    def fake(self, prompt):
        calls.append(1)
        n = prompt.count("\n[") + 1
        return "here you go: " + json.dumps([{"i": i, "score": 0.5} for i in range(n)])

    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(LLMScorer, "_complete", fake)
    cfg = {**S.raw, "sentiment": {**S.raw["sentiment"], "engine": "llm"}}

    class Cfg:
        def __getitem__(self, k): return cfg[k]

    posts = pd.DataFrame({"title": [""] * 30, "text": [f"삼전 떡상 {i}" for i in range(30)]})
    out = score_posts(posts, Cfg(), tmp_path)
    assert (out["sentiment"] == 0.5).all() and (out["sentiment_engine"] == "llm").all()
    assert engine_agreement(out)["direction_agreement"] == 1.0
    score_posts(posts, Cfg(), tmp_path)          # second run is served from cache
    assert len(calls) == 1
