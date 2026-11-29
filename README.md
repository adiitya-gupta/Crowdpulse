# CrowdPulse

CrowdPulse measures what retail traders in Hong Kong and Korea are saying about 10 stocks (5 on HKEX, 5 on KRX). It turns that chatter into a sentiment score and tests whether the score helps forecast the next hourly price bar. The output is one self-contained HTML report: a ranked board for each exchange, a card for each stock, and an honest validation section.

Built for the CrowdWisdomTrading AI-agent intern assessment.

![Report preview (demo data)](docs/report-preview.png)

## Quick start

```bash
git clone <this repo> && cd crowdpulse
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py demo      # full pipeline on synthetic data, no keys needed -> output/report_demo.html
cp .env.example .env     # add APIFY_TOKEN and EXA_API_KEY
python main.py doctor    # checks each key and scraper with tiny inputs (costs cents)
python main.py run       # live run -> output/report.html
python main.py check     # later: scores the saved forecasts against the bars that actually printed
pytest -q                # 28 tests, including the no-lookahead test
```

Python 3.10 or newer.

## How the brief maps to the code

| Brief | Where it lives |
|---|---|
| 2 social sources per exchange, via Apify | HK: **LIHKG + Telegram**, KR: **Naver 종목토론실 + Telegram**. See `crowdpulse/sources/` |
| 5 assets per exchange, ticker / cashtag / keyword search, last 10 days | `config.yaml`: codes, cashtags, local-language names and exclusion lists |
| Timestamps in UTC, text, engagement, follower counts | One shared schema in `crowdpulse/text.py`. Every source converts its local time to UTC |
| Aligned with price bars | `crowdpulse/align.py` (the rule is explained below) |
| News from Exa | `crowdpulse/news.py`: one English and one local-language query per stock |
| Per ticker: name, price, sentiment, direction, position, support/resistance | `crowdpulse/signals.py`, `crowdpulse/levels.py` |
| "Let's see your creativity" | Mention velocity, verified-holder sentiment, crowd-vs-news gap, divergence and euphoria flags, the posts moving the mood, and a placebo test |
| Visual report sorted by mentions / sentiment, per exchange | `output/report.html`. The board can be re-sorted in place |
| Predict n+1 and check results | Walk-forward evaluation, a forecast log, and `python main.py check` |

## Data sources

| Exchange | Source | Apify actor | Why this one |
|---|---|---|---|
| KR | Naver Finance 종목토론실 | `hgservices/naver-stock-discussion-scraper` | Each KRX stock has its own board, so there's no keyword guessing. Naver also flags posts from *verified shareholders*. |
| KR | Telegram | `automation-lab/telegram-scraper` | Public Korean market channels. Server-side keyword filter, and gives view counts and subscriber numbers. |
| HK | LIHKG | `claude_code_reviewer/lihkg-scraper-en` | Hong Kong's main retail forum. Site-wide keyword search, then thread replies, which carry their own timestamps. |
| HK | Telegram | `automation-lab/telegram-scraper` | Chinese-language market channels covering HK stocks. |
| both | News | Exa `POST /search`, `category: news` | Recent articles per stock, in English and the local language. |
| both | Prices | Yahoo Finance (`yfinance`) | Hourly bars for features, daily bars for support/resistance, `^HSI` / `^KS11` for the market factor. |

I skipped KakaoTalk open chats and Blind because both need a logged-in account. Futu, AAStocks and Daum had no reliable public discussion scraper on Apify when I checked, so those would have needed a custom actor. Actor IDs, channel lists and limits all live in `config.yaml`, so swapping a source is a config change.

Raw actor output is cached in `data/raw/` and keyed by the input. Re-running the analysis never re-spends Apify credit, and the cache files are the exact data each run used.

## What "n+1" means here, and how posts meet prices

**n+1 is the next hourly bar.** With 10 days of chatter there are only about 7 trading sessions, so daily bars would give 7 rows per stock, which is too few to validate anything. Hourly bars give about 45 rows per stock and about 450 across the panel.

**The alignment rule** is the one place this kind of project usually leaks the future:

> A post written at time *t* counts toward the first bar that **closes after** *t*.

The features for bar *k* only contain posts written before bar *k* closed, and the target is bar *k+1*'s return. Some consequences:

- A Naver post at 20:00 KST Monday lands in Tuesday's 09:00–10:00 bar, never in Monday's last bar.
- A post written exactly at a bar's close goes to the *next* bar, because the price had already printed.
- HK bars respect the lunch break: Yahoo's 11:30 bar ends at 12:00, not 12:30.
- Posts written after the last available close are counted in the report ("posts since the last close") but not forced into a bar.

`tests/test_no_lookahead.py` checks this directly. It scrambles every price, post and news item after a cut-off and asserts that no feature before the cut-off changes. I also checked that the test fails when a one-bar leak is planted on purpose.

## Sentiment

General-purpose sentiment models are trained on reviews and news, and they don't know retail slang. So the default scorer is a **retail-trader lexicon** for Korean, Cantonese and English (`crowdpulse/sentiment/lexicon.py`). It covers terms like 떡상 / 떡락 (rocket / crash), 물렸다 (stuck holding a loser), 설거지 (insiders dumping on retail), 上車 (buying in), 坐艇 (bag-holding), 插水 (plunging) and 炒燶 (got burned). It handles negation (唔會跌 "won't fall" reads bullish) and longest-match, so 創新高 isn't also counted as 新高.

Each post is weighted by engagement on a log scale: likes, reposts, views and followers. A viral post counts for more without drowning everything else.

Setting `sentiment.engine: llm` re-scores every post with Claude or any OpenAI-compatible model (the live run used Gemini Flash-Lite through Google's OpenAI-compatible endpoint; see `.env.example`), in cached batches of 40. Without an LLM key the pipeline falls back to the lexicon automatically. The report then shows how often the lexicon and the LLM agree on direction.

## Model and validation

Features for each stock and hourly bar:

- **Price:** 1/3/6-bar returns, volatility, volume z-score, position in the recent range, index return, and whether the next bar opens a new session.
- **Sentiment:** 6- and 18-bar engagement-weighted mood, mood momentum, bull/bear balance, mention spike against the stock's own history, forum vs Telegram mood, decayed news tone, and the crowd-vs-news gap.

**The headline model was fixed in advance:** ridge regression on 5 price and 4 sentiment inputs, with strong shrinkage (about 200 training rows means few inputs and a large penalty). Four benchmarks run next to it:

| Model | Why it's there |
|---|---|
| Naive (next price = last price) | The bar any forecast must clear |
| Ridge, price only | Ablation: does sentiment add anything beyond price? |
| Sentiment only | Is there any signal in the chatter on its own? |
| Gradient boosting, all 17 features | Would a non-linear model do better, or just overfit? |

**Walk-forward with purging.** At each hourly decision time *t*, every model is refit on the rows whose *outcome* was already known at *t* (`next_bar_end <= t`), and then predicts the bars closing at *t*. Training targets are winsorised at 5σ.

**Metrics** (all out of sample):

- Mean absolute error and RMSE in basis points, and price MAPE
- Direction hit rate, with a one-sided binomial p-value against a coin flip
- Spearman information coefficient
- Out-of-sample R² relative to naive
- A Diebold–Mariano test against naive
- A paper long/short backtest that only trades when the forecast beats a 15 bps hurdle, and pays 10 bps on every position change

**Placebo test.** The whole walk-forward is re-run 30 times with the sentiment features shuffled in time inside each stock. If real chatter doesn't beat shuffled chatter, the report says the edge isn't distinguishable from luck.

**The live check is the strictest test.** Every `run` appends its forecasts to `output/forecast_log.csv`. `check` fills in the bar that actually printed, so the forecast was on record before the outcome existed.

## Results (live run, 19–29 Nov 2026)

**Data:** 162 LIHKG posts, 86 HK Telegram messages, 2,938 Naver posts, 47 KR Telegram messages, and 229 Exa news articles. Every post was scored by Gemini Flash-Lite. That gave 165 out-of-sample hourly predictions across the 10 stocks.

| Model | Mean abs. error | Direction right | IC |
|---|---|---|---|
| Naive (next price = last price) | 90.4 bps | – | – |
| Ridge, price + sentiment (headline, fixed in advance) | 93.9 bps | 55.1% | +0.070 |
| Ridge, price only | 92.4 bps | 59.0% | +0.049 |
| **Sentiment only** | **89.4 bps** | **57.7%** | **+0.200** |
| Gradient boosting, all features | 122.2 bps | 48.7% | +0.005 |

What this says:

- **Only the sentiment model beat naive.** It had the lowest error (89.4 vs 90.4 bps) and by far the best ranking of next-hour moves (IC +0.20). It called direction right 57.7% of the time, against 48.7% for "always up" and 51.3% for "always down".
- **One week of data is noisy, and the numbers show it.** On the window one day earlier (18–28 Nov), the same sentiment model hit 64.4% with LLM scoring and 65.6% with the lexicon. Shifting the window by a day moved it to 57.7%. The direction of the finding held, but the size didn't.
- **The headline model did not beat naive** (93.9 vs 90.4 bps). I kept the model chosen in advance as the headline instead of promoting the winner after seeing results. Its placebo test gave p = 0.06: real chatter ranked better than most shuffled versions, but not past the usual 5% bar.
- **Retail mood differs a lot by source.** Naver posters were net bearish (−0.13, 51% bearish posts). Broker-run Telegram channels were net bullish (+0.30), a familiar sell-side optimism. LIHKG was mostly neutral chatter (+0.03).
- **Read this as a promising lead to test on more history, not a proven edge.**

The full numbers, charts and per-stock cards are in `output/report.html`. The live-check table fills in after `python main.py check`.

## Project layout

```
main.py                     CLI: run | demo | doctor | check
config.yaml                 universe, sources, actor IDs, model settings
crowdpulse/
  apify.py                  REST client: start run -> poll -> read dataset, with a raw cache
  sources/                  naver.py, lihkg.py, telegram.py -> one shared post schema
  news.py                   Exa search, dedupe
  prices.py                 Yahoo bars + session-aware bar_end (lunch breaks, closing bell)
  text.py                   schema, ticker matching with exclusions, dedupe, engagement weight
  sentiment/                lexicon.py (default), llm.py (optional), comparison
  align.py                  post -> bar assignment, per-bar aggregation
  features.py               model table, strictly causal
  levels.py                 swing-cluster support/resistance + floor pivots
  model.py                  walk-forward, benchmarks, metrics, placebo, final forecast
  signals.py                per-ticker card: direction, position, flags, top posts
  forecast_log.py           forecast log + later scoring
  doctor.py                 pre-flight check of keys and actors
  demo.py                   synthetic market for keyless runs and tests
  report/                   Jinja template + Plotly charts -> one HTML file
tests/                      alignment, no-lookahead, lexicon, sources, live path (mocked), levels, costs
```

## Limits

- **Ten days is a small sample.** A real but modest edge can fail to reach significance, and an apparent edge can be luck. That's why the report leads with p-values, an ablation and a placebo test, not just accuracy.
- **Naver coverage is uneven.** The Naver actor returns the newest posts first, and I capped it at 600 per stock (it bills per post). Samsung and SK hynix boards are so busy that 600 posts reached back less than a day, all written after Friday's close, so the model saw almost no Naver mood for those two during trading hours. Hyundai was covered for about 2.5 days, Kakao and EcoPro for about 5. Covering the full window for the two mega-caps would mean scraping many thousands of posts per run.
- **The lexicon misses sarcasm.** The LLM engine fixes most of that, at some cost.
- **Telegram leans professional.** Many of these channels are broker and news desks, so they carry less retail mood than LIHKG or Naver. The model sees forum and channel mood as separate inputs.
- **Holidays.** Exchange holidays just show up as missing bars. Nothing is interpolated across them.
- **SHORT is a model view, not a trade.** HK only allows short selling in designated securities, and Korea has its own rules.

Research output, not investment advice.
