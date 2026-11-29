"""Renders the single-file HTML report (output/report.html).

Charts are Plotly, embedded once with plotly.js inline, so the file opens
offline and can be emailed as-is. Colour roles are fixed: blue = bullish /
pushes the forecast up, red = bearish / pushes it down, grey = neutral.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader
from plotly.offline import get_plotlyjs

from .. import forecast_log
from ..align import assign_to_bars
from ..model import HEADLINE

BULL, BEAR, NEUTRAL = "#257de0", "#ec4647", "#9aa3af"
INK, INK2, HAIR = "#17202c", "#5b6676", "#dde2e9"
FONT = "IBM Plex Sans, 'IBM Plex Sans KR', 'Noto Sans TC', system-ui, sans-serif"
MODEL_LABEL = {"naive": "Naive (last price)", "ridge_full": "Ridge, price + sentiment",
               "ridge_price": "Ridge, price only", "sentiment_only": "Sentiment only",
               "gbm_full": "Gradient boosting, all features"}
SOURCE_LABEL = {"naver": "Naver", "lihkg": "LIHKG", "telegram": "Telegram"}


# ---------- formatting helpers (registered as Jinja filters) ----------

def fmt_price(x, cur):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:,.0f}" if cur == "KRW" else f"{x:,.2f}"


def fmt_pct(x, digits=1, sign=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x * 100:+.{digits}f}%" if sign else f"{x * 100:.{digits}f}%"


def fmt_num(x, digits=2, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:+.{digits}f}" if sign else f"{x:,.{digits}f}"


def tone(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "neutral"
    return "bull" if x > 0.15 else "bear" if x < -0.15 else "neutral"


# ---------- charts ----------

def _layout(fig, height, **kw):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, size=12, color=INK2),
        showlegend=False, hoverlabel=dict(font_family=FONT, bgcolor="white", bordercolor=HAIR), **kw)
    fig.update_xaxes(showgrid=False, linecolor=HAIR, ticks="", tickfont=dict(size=11))
    fig.update_yaxes(gridcolor=HAIR, gridwidth=1, zeroline=False, tickfont=dict(size=11))
    return fig


def _html(fig) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"displayModeBar": False, "responsive": True})


def price_chart(bars: pd.DataFrame, card: dict, tz: str, sessions: int = 5) -> str:
    b = bars.sort_values("bar_end").copy()
    b["local"] = b["bar_end"].dt.tz_convert(tz)
    days = b["local"].dt.date.unique()[-sessions:]
    b = b[b["local"].dt.date.isin(days)]
    labels = b["local"].dt.strftime("%a %H:%M").tolist()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=labels, y=b["close"], mode="lines", line=dict(color=INK, width=2),
                             hovertemplate="%{x}<br>close %{y:,.2f}<extra></extra>"))
    lo_y, hi_y = b["low"].min(), b["high"].max()
    for lv, name in [(x["level"], "S") for x in card["support"]] + [(x["level"], "R") for x in card["resistance"]]:
        if lo_y * 0.95 < lv < hi_y * 1.05:
            fig.add_hline(y=lv, line=dict(color=BEAR if name == "R" else BULL, width=1), opacity=0.55,
                          annotation_text=f"{name} {lv:,.0f}" if card["currency"] == "KRW" else f"{name} {lv:,.2f}",
                          annotation_position="right", annotation_font=dict(size=10, color=INK2))
    if not math.isnan(card["pred_close"]):
        col = BULL if card["pred_ret"] > 0 else BEAR
        fig.add_trace(go.Scatter(
            x=[labels[-1], "n+1"], y=[card["price"], card["pred_close"]], mode="lines+markers",
            line=dict(color=col, width=2), marker=dict(size=[0, 9], color=col, line=dict(color="white", width=2)),
            error_y=dict(type="data", symmetric=False, array=[0, card["band_high"] - card["pred_close"]],
                         arrayminus=[0, card["pred_close"] - card["band_low"]], color=col, thickness=1, width=6),
            hovertemplate="n+1 forecast %{y:,.2f}<extra></extra>"))
    fig = _layout(fig, 210)
    step = max(1, len(labels) // 5)
    fig.update_xaxes(type="category", tickvals=labels[::step] + ["n+1"])
    fig.update_layout(margin=dict(l=8, r=56, t=8, b=8))
    return _html(fig)


def sentiment_chart(placed: pd.DataFrame, bars: pd.DataFrame, tz: str, sessions: int = 5) -> str:
    b = bars.sort_values("bar_end").copy()
    b["local"] = b["bar_end"].dt.tz_convert(tz)
    days = b["local"].dt.date.unique()[-sessions:]
    b = b[b["local"].dt.date.isin(days)]
    agg = (placed.assign(ws=placed["weight"] * placed["sentiment"])
           .groupby("bar_end").agg(ws=("ws", "sum"), w=("weight", "sum"), n=("post_id", "size")))
    b = b.merge(agg, left_on="bar_end", right_index=True, how="left").fillna({"ws": 0, "w": 0, "n": 0})
    s = np.where(b["w"] > 0, b["ws"] / b["w"].replace(0, np.nan), 0.0)
    labels = b["local"].dt.strftime("%a %H:%M").tolist() + ["n+1"]
    s = np.append(s, np.nan)
    b = pd.concat([b, pd.DataFrame({"n": [0]})], ignore_index=True)
    colors = [BULL if v > 0.05 else BEAR if v < -0.05 else NEUTRAL for v in np.nan_to_num(s)]
    fig = go.Figure(go.Bar(x=labels, y=s, marker=dict(color=colors, line=dict(width=0)),
                           customdata=b["n"], hovertemplate="%{x}<br>mood %{y:+.2f} from %{customdata:.0f} posts<extra></extra>"))
    fig = _layout(fig, 120)
    step = max(1, len(labels) // 5)
    fig.update_xaxes(type="category", tickvals=labels[::step], showticklabels=False)
    lim = max(0.3, float(np.nanmax(np.abs(s))) * 1.1)
    fig.update_yaxes(range=[-lim, lim], tickvals=[-round(lim, 1), 0, round(lim, 1)], zeroline=True, zerolinecolor=INK2)
    fig.update_layout(bargap=0.25, margin=dict(l=8, r=56, t=4, b=4))
    return _html(fig)


def pnl_chart(curves: dict) -> str:
    fig = go.Figure()
    order = [m for m in curves if m != HEADLINE] + [HEADLINE]
    ends = {}
    for m in order:
        c = curves[m]
        idx = pd.DatetimeIndex(c.index)
        idx = idx.tz_localize("UTC") if idx.tz is None else idx
        x = idx.tz_convert("Asia/Hong_Kong").strftime("%d %b %H:%M").tolist()
        head = m == HEADLINE
        fig.add_trace(go.Scatter(x=x, y=c.values, mode="lines", name=MODEL_LABEL[m],
                                 line=dict(color=INK if head else "#b4bcc7", width=2.5 if head else 1.5),
                                 hovertemplate=f"{MODEL_LABEL[m]}<br>%{{x}}<br>%{{y:+.2f}}%<extra></extra>"))
        ends[m] = (x[-1], float(c.values[-1]))
    # direct labels at the line ends, nudged apart so they never overlap
    vals = [v for _, v in ends.values()]
    gap = 0.09 * (max(vals) - min(vals) + 0.5)
    placed = []
    for m, (xe, ye) in sorted(ends.items(), key=lambda kv: kv[1][1]):
        y = ye if not placed or ye - placed[-1] >= gap else placed[-1] + gap
        placed.append(y)
        fig.add_annotation(x=xe, y=y, text=MODEL_LABEL[m], showarrow=False, xanchor="left", xshift=6,
                           font=dict(size=11, color=INK if m == HEADLINE else INK2))
    fig = _layout(fig, 300)
    longest = max(ends, key=lambda m: len(curves[m]))
    idx = pd.DatetimeIndex(curves[longest].index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    cats = idx.tz_convert("Asia/Hong_Kong").strftime("%d %b %H:%M").tolist()
    step = max(1, len(cats) // 4)
    # fixed range: otherwise Plotly widens the axis to fit the end labels and squashes the lines
    fig.update_xaxes(type="category", tickvals=cats[::step], ticktext=[c[:6] for c in cats[::step]],
                     tickangle=0, range=[-0.5, len(cats) - 0.5])
    fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinecolor=HAIR)
    fig.update_layout(margin=dict(l=8, r=190, t=8, b=8))
    return _html(fig)


def placebo_chart(placebo: dict) -> str:
    fig = go.Figure(go.Histogram(x=placebo["placebo_ics"], nbinsx=14, marker=dict(color="#c3cad3", line=dict(width=0)),
                                 hovertemplate="IC %{x}<br>%{y} shuffled runs<extra></extra>"))
    fig.add_vline(x=placebo["real_ic"], line=dict(color=INK, width=2),
                  annotation_text=f"real sentiment  IC {placebo['real_ic']:+.3f}", annotation_position="top right",
                  annotation_font=dict(size=11, color=INK))
    fig = _layout(fig, 210)
    fig.update_xaxes(title=dict(text="information coefficient", font=dict(size=11)))
    fig.update_layout(bargap=0.08)
    return _html(fig)


def coef_chart(coefs: pd.Series) -> str:
    c = coefs.iloc[::-1] * 1e4
    names = {"ret_1": "last bar return", "ret_3": "3-bar return", "vol_6": "volatility", "mkt_ret_1": "index return",
             "overnight_next": "next bar is an open", "sent_6": "crowd mood (6 bars)", "sent_mom": "mood momentum",
             "mention_z": "mention spike", "news_sent": "news tone"}
    fig = go.Figure(go.Bar(y=[names.get(i, i) for i in c.index], x=c.values, orientation="h",
                           marker=dict(color=[BULL if v > 0 else BEAR for v in c.values], line=dict(width=0)),
                           hovertemplate="%{y}: %{x:+.2f} bps per 1 sd<extra></extra>"))
    fig = _layout(fig, 260)
    fig.update_xaxes(ticksuffix=" bps", zeroline=True, zerolinecolor=INK2, showgrid=True, gridcolor=HAIR)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(bargap=0.35)
    return _html(fig)


# ---------- assembly ----------

def _headline(cards: pd.DataFrame, metrics: pd.DataFrame) -> list[str]:
    lines = []
    loud = cards.sort_values("mentions", ascending=False).iloc[0]
    lines.append(f"The loudest name is {loud['name']}, with {loud['mentions']:,} posts in the window.")
    bull = cards.sort_values("sentiment_48h", ascending=False).iloc[0]
    bear = cards.sort_values("sentiment_48h").iloc[0]
    lines.append(f"The crowd is most bullish on {bull['name']} ({bull['sentiment_48h']:+.2f}) "
                 f"and most bearish on {bear['name']} ({bear['sentiment_48h']:+.2f}) over the last 48 hours.")
    m = metrics.set_index("model")
    h, n = m.loc[HEADLINE], m.loc["naive"]
    verdict = "beat" if h["mae_bps"] < n["mae_bps"] else "did not beat"
    lines.append(f"Out of sample, the forecast called direction right {h['hit_rate']:.0%} of the time over "
                 f"{int(h['hit_n'])} bars and {verdict} the naive last-price forecast on error "
                 f"({h['mae_bps']:.0f} vs {n['mae_bps']:.0f} bps).")
    return lines


def build_report(settings, r) -> Path:
    env = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=True)
    env.filters.update(price=fmt_price, pct=fmt_pct, num=fmt_num, tone=tone,
                       src=lambda s: SOURCE_LABEL.get(s, s), mlabel=lambda m: MODEL_LABEL.get(m, m))

    cards = r.cards.copy()
    posts = r.posts
    exchanges = []
    for code, ex in settings.exchanges.items():
        c = cards[cards["exchange"] == code].sort_values("mentions", ascending=False)
        max_m = max(1, c["mentions"].max())
        max_s = max(0.2, c["sentiment_48h"].abs().max())
        rows = []
        for _, card in c.iterrows():
            d = card.to_dict()
            d["m_width"] = round(100 * d["mentions"] / max_m, 1)
            d["s_width"] = round(50 * min(1, abs(d["sentiment_48h"]) / max_s), 1)
            d["s_side"] = "neg" if d["sentiment_48h"] < 0 else "pos"
            tb = r.bars[r.bars["ticker"] == d["ticker"]]
            tp = posts[(posts["ticker"] == d["ticker"])]
            placed, _ = assign_to_bars(tp, tb, "created_at")
            d["price_chart"] = price_chart(tb, d, ex.timezone)
            d["sent_chart"] = sentiment_chart(placed, tb, ex.timezone)
            d["last_close_local"] = pd.Timestamp(d["last_close_at"]).tz_convert(ex.timezone).strftime("%a %d %b %H:%M")
            rows.append(d)
        exchanges.append({"code": code, "name": ex.name, "currency": ex.currency, "sources": ex.sources,
                          "rows": rows, "n_posts": int(posts[posts["exchange"] == code].shape[0])})

    metrics = r.metrics.copy()
    log_path = settings.output_dir / "forecast_log.csv"
    live_check = forecast_log.summary(pd.read_csv(log_path)) if log_path.exists() else None

    src_counts = posts.groupby(["exchange", "source"]).size().to_dict()
    ctx = {
        "mode": r.mode, "now": r.now, "since": r.since,
        "now_hk": r.now.tz_convert("Asia/Hong_Kong").strftime("%d %b %Y, %H:%M HKT"),
        "window": f"{r.since:%d %b} – {r.now:%d %b %Y}",
        "headline": _headline(cards, metrics),
        "exchanges": exchanges,
        "metrics": metrics.to_dict("records"),
        "headline_model": HEADLINE,
        "by_exchange": r.extra["by_exchange"].to_dict("records"),
        "placebo": r.extra.get("placebo"),
        "pnl_chart": pnl_chart(r.extra["curves"]),
        "placebo_chart": placebo_chart(r.extra["placebo"]) if r.extra.get("placebo") else "",
        "coef_chart": coef_chart(r.coefs),
        "lineage": r.lineage, "src_counts": src_counts,
        "settings": settings.raw, "live_check": live_check,
        "plotlyjs": get_plotlyjs(),
        "news_total": int(len(r.news)),
    }
    html = env.get_template("template.html.j2").render(**ctx)
    out = settings.output_dir / ("report_demo.html" if r.mode == "demo" else "report.html")
    out.write_text(html, encoding="utf-8")
    return out
