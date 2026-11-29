"""Synthetic market + chatter, for running the whole pipeline offline.

`python main.py demo` uses this so anyone can see the report and test
the code without API keys. Nothing here is real: prices follow a random
walk, and posts are generated from templates. A hidden "crowd mood"
drives both the posts and (weakly) the next bar's return, so the demo
also tests whether the validation can find a known signal. The signal is
deliberately strong (it explains ~10% of next-bar variance) because ten
days is a small sample: a realistic, much weaker edge would be lost in
the noise, which is exactly the caveat the live report states.
Every page of the demo report is stamped SYNTHETIC DATA.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .prices import bar_end
from .text import POST_COLUMNS, finalize

BASE_PRICE = {"0700.HK": 520.0, "9988.HK": 118.0, "3690.HK": 142.0, "1810.HK": 46.0, "1211.HK": 330.0,
              "005930.KS": 61000.0, "000660.KS": 195000.0, "005380.KS": 228000.0,
              "035720.KS": 41000.0, "086520.KQ": 96000.0, "^HSI": 19800.0, "^KS11": 2650.0}
LOUDNESS = {"0700.HK": 3.0, "9988.HK": 2.6, "3690.HK": 1.4, "1810.HK": 2.2, "1211.HK": 1.2,
            "005930.KS": 4.0, "000660.KS": 2.5, "005380.KS": 1.2, "035720.KS": 1.8, "086520.KQ": 2.8}

KO_BULL = ["떡상 가즈아", "오늘 반등 나온다", "저점매수 성공", "외국인 순매수 들어옴", "신고가 간다", "실적개선 호재 떴다",
           "추매 완료 존버", "불기둥 나왔네", "목표가 상향 리포트 나옴", "줍줍 기회"]
KO_BEAR = ["또 떡락이냐", "물렸다 손절각", "설거지 당했네", "악재 터짐", "개미지옥 탈출하고싶다", "하락 끝이 없네",
           "외국인 순매도 계속", "고점에 물림", "반토막 각", "파란불 또 시작"]
KO_NEUT = ["오늘 거래량 많네요", "다들 몇주 들고계심?", "점심 뭐 먹지 ㅋㅋ", "공시 언제 나와요", "뉴스 보신분?"]
ZH_BULL = ["今日勁升 上車", "見底反彈 加注", "業績超預期 睇好", "突破阻力 有肉食", "撈底成功 🚀", "創新高 發達"]
ZH_BEAR = ["又插水 坐艇", "炒燶咗 止蝕", "跌穿支持位 破位", "利淡消息 走貨", "頂唔順 落車", "大跌 輸錢"]
ZH_NEUT = ["今日成交好多", "有冇人知幾時出業績", "食咗飯未", "邊個有睇新聞", "下晝再算"]
EN_NEWS_BULL = ["{n} shares rally after upbeat guidance", "Analysts upgrade {n} on margin outlook",
                "{n} beats estimates as demand holds up", "{n} announces new buyback programme"]
EN_NEWS_BEAR = ["{n} shares slump as regulator opens probe", "{n} downgraded on weak demand",
                "{n} misses estimates, cuts guidance", "{n} falls as sector sell-off deepens"]


def _sessions(ex, start, end, interval):
    tz = ex.timezone
    days = pd.bdate_range(start.tz_convert(tz).date(), end.tz_convert(tz).date())
    starts = []
    for d in days:
        t = pd.Timestamp(d).tz_localize(tz) + timedelta(hours=ex.open.hour, minutes=ex.open.minute)
        close = pd.Timestamp(d).tz_localize(tz) + timedelta(hours=ex.close.hour, minutes=ex.close.minute)
        while t < close:
            if not any(t.time() >= a and t.time() < b for a, b in ex.breaks):
                starts.append(t)
            nxt = bar_end(t, ex, interval)
            # after a break, the next bar starts when the break ends
            for a, b in ex.breaks:
                if nxt.time() == a:
                    nxt = pd.Timestamp(nxt.date()).tz_localize(tz) + timedelta(hours=b.hour, minutes=b.minute)
            t = nxt
    return [s for s in starts if start <= s.tz_convert("UTC") <= end]


def generate(settings, now_utc, seed: int = 11):
    rng = np.random.default_rng(seed)
    interval = timedelta(minutes=int(settings["bar_interval"].rstrip("m")))
    now = pd.Timestamp(now_utc)
    start = now - pd.Timedelta(days=settings["level_history_days"])
    since = now - pd.Timedelta(days=settings["lookback_days"])
    bars, idx_bars, posts, news = [], [], [], []

    for ex in settings.exchanges.values():
        starts = _sessions(ex, start, now - interval, interval)
        ends = [bar_end(s, ex, interval) for s in starts]
        n = len(starts)
        overnight = np.array([0] + [int(starts[i].date() != starts[i - 1].date()) for i in range(1, n)])
        mkt = rng.normal(0, 0.0035, n) + overnight * rng.normal(0, 0.006, n)

        def mk(sym, rets):
            close = BASE_PRICE[sym] * np.exp(np.cumsum(rets))
            opn = np.concatenate([[close[0]], close[:-1]])
            spread = np.abs(rng.normal(0, 0.003, n)) * close
            return pd.DataFrame({
                "exchange": ex.code, "ticker": sym,
                "bar_start": pd.DatetimeIndex(starts).tz_convert("UTC"),
                "bar_end": pd.DatetimeIndex(ends).tz_convert("UTC"),
                "open": opn, "high": np.maximum(opn, close) + spread, "low": np.minimum(opn, close) - spread,
                "close": close, "volume": rng.lognormal(13, 0.5, n) * (1 + 2 * np.abs(rets) / 0.006),
            })

        idx_bars.append(mk(ex.index, mkt))
        for t in ex.tickers:
            mood = np.zeros(n)
            for i in range(1, n):
                mood[i] = 0.92 * mood[i - 1] + rng.normal(0, 0.18)
            sig = 0.0065
            rets = 1.1 * mkt + rng.normal(0, sig, n) + overnight * rng.normal(0, 0.01, n)
            rets[1:] += 0.008 * mood[:-1]           # planted signal - deliberately strong, see module docstring
            df = mk(t.symbol, rets)
            bars.append(df)

            # chatter: louder on big moves, during the session, and for retail favourites
            for i in range(n):
                if df["bar_end"].iloc[i] < since:
                    continue
                lo = df["bar_end"].iloc[i - 1] if i > 0 else df["bar_start"].iloc[i]
                hi = df["bar_end"].iloc[i]
                span_h = max(1.0, (hi - lo).total_seconds() / 3600)
                move = abs(rets[i]) / sig
                lam = 2.2 * LOUDNESS[t.symbol] * (1 + 1.2 * move) * (1.6 if span_h < 2 else 0.25 * span_h)
                for src in ex.sources:
                    k = rng.poisson(lam * (1.0 if src != "telegram" else 0.25))
                    for _ in range(k):
                        p_bull = 1 / (1 + np.exp(-(1.6 * mood[i] + 0.3 * rets[i] / sig)))
                        u = rng.random()
                        cls = "neutral" if u < 0.35 else ("bull" if rng.random() < p_bull else "bear")
                        when = lo + (hi - lo) * rng.random()
                        posts.append(_post(rng, src, ex.code, t, cls, when))
            end_idx = pd.DatetimeIndex(ends).tz_convert("UTC")
            for d in pd.date_range(since.normalize(), now.normalize(), freq="D"):
                for _ in range(rng.poisson(1.3)):
                    i = min(n - 1, int(end_idx.searchsorted(d)))
                    good = rng.random() < 1 / (1 + np.exp(-1.2 * mood[i]))
                    tmpl = rng.choice(EN_NEWS_BULL if good else EN_NEWS_BEAR)
                    news.append({"exchange": ex.code, "ticker": t.symbol, "query": "demo",
                                 "title": tmpl.format(n=t.name) + f" ({d:%b %d}, item {rng.integers(1, 99)})", "url": f"https://example.com/demo-news/{rng.integers(1e9)}",
                                 "published_at": d + pd.Timedelta(hours=float(rng.uniform(0, 23))),
                                 "snippet": ""})

    hourly = pd.concat(bars, ignore_index=True)
    index_bars = pd.concat(idx_bars, ignore_index=True)
    daily = _daily(hourly, settings)
    hist_cut = now - pd.Timedelta(days=settings["price_history_days"])
    hourly = hourly[hourly["bar_end"] >= hist_cut].reset_index(drop=True)
    index_bars = index_bars[index_bars["bar_end"] >= hist_cut].reset_index(drop=True)
    post_df = finalize(pd.DataFrame(posts, columns=POST_COLUMNS))
    post_df = post_df[post_df["created_at"] <= now]
    news_df = pd.DataFrame(news)
    news_df = news_df[pd.to_datetime(news_df["published_at"], utc=True) <= now]
    return hourly, index_bars, daily, post_df.reset_index(drop=True), news_df.reset_index(drop=True)


def _daily(hourly, settings):
    out = []
    for sym, g in hourly.groupby("ticker"):
        ex = settings.exchanges[g["exchange"].iloc[0]]
        day = g["bar_end"].dt.tz_convert(ex.timezone).dt.date
        d = g.groupby(day).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                               close=("close", "last"), volume=("volume", "sum")).reset_index(names="date")
        d["date"] = pd.to_datetime(d["date"])
        out.append(d.assign(ticker=sym, exchange=ex.code))
    return pd.concat(out, ignore_index=True)


def _post(rng, src, ex, t, cls, when):
    if ex == "KR":
        pool = {"bull": KO_BULL, "bear": KO_BEAR, "neutral": KO_NEUT}[cls]
    else:
        pool = {"bull": ZH_BULL, "bear": ZH_BEAR, "neutral": ZH_NEUT}[cls]
    fill_ko = ["", "ㅋㅋ", "ㅠㅠ", "진짜", "오늘", "내일", "솔직히", "형들", "!!", "...", "ㄹㅇ"]
    fill_zh = ["", "啦", "喎", "真係", "今日", "聽日", "老實講", "巴打", "!!", "...", "hehe"]
    fill = fill_ko if ex == "KR" else fill_zh
    parts = [t.local_name, str(rng.choice(fill)), str(rng.choice(pool))]
    if rng.random() < 0.4:
        parts.append(str(rng.choice(pool if rng.random() < 0.7 else fill)))
    text = " ".join(x for x in parts if x) + f" #{rng.integers(1, 999)}"
    likes = int(rng.lognormal(0.6, 1.1))
    return {
        "source": src, "exchange": ex, "ticker": t.symbol,
        "post_id": f"demo:{src}:{rng.integers(1e12)}", "created_at": when,
        "title": "", "text": text, "author": f"user{rng.integers(1e5)}",
        "likes": likes, "dislikes": int(rng.lognormal(0, 0.9)) if src != "telegram" else None,
        "views": int(rng.lognormal(4 if src != "telegram" else 8, 0.8)),
        "reposts": None, "replies": int(rng.poisson(1.5)),
        "author_followers": int(rng.lognormal(9, 1)) if src == "telegram" else None,
        "holder_verified": bool(rng.random() < 0.3) if src == "naver" else None,
        "url": None,
    }
