"""Runs the *live* code path end to end with the network replaced by
canned actor payloads, so a field-name or wiring mistake in the live
branch fails here rather than on the day of the run."""
import numpy as np
import pandas as pd

from crowdpulse import demo, pipeline
from crowdpulse.config import load_settings

NOW = pd.Timestamp("2026-11-27T09:00:00Z")


def fake_actor(self, actor, run_input, use_cache=True):
    rng = np.random.default_rng(len(actor))
    times = pd.date_range(NOW - pd.Timedelta(days=9), NOW, freq="7min")
    out = []
    if "naver" in actor:
        words = ["떡상 가즈아", "물렸다 손절", "반등 나온다", "설거지 당함", "그냥 그렇네"]
        for i, t in enumerate(times):
            code = run_input["stocks"][i % len(run_input["stocks"])]
            out.append({"type": "post", "stockCode": code, "postId": str(i), "title": f"{words[i % 5]} {i}",
                        "text": "", "writtenAt": t.tz_convert("Asia/Seoul").isoformat(), "views": int(rng.integers(5, 500)),
                        "likes": int(rng.integers(0, 9)), "dislikes": 0, "isHolderVerified": bool(i % 3 == 0),
                        "postType": "normal", "isCleanbotPassed": True, "url": "u"})
    elif "lihkg" in actor and run_input["mode"] == "search":
        for i, kw in enumerate(run_input["keywords"]):
            out.append({"thread_id": 1000 + i, "title": f"{kw} 今日勁升", "content": "", "like_count": 3,
                        "dislike_count": 1, "reply_count": 50, "created_at": times[i * 20].isoformat(),
                        "thread_url": "x", "source_query": kw})
    elif "lihkg" in actor:
        for j, tid in enumerate(run_input["threadIds"]):
            for k in range(60):
                t = times[(j * 37 + k * 11) % len(times)]
                out.append({"reply_id": f"{tid}-{k}", "thread_id": int(tid), "own_text": ["上車", "坐艇", "插水", "見底反彈"][k % 4] + f" {k}",
                            "like_count": k % 5, "dislike_count": 0, "created_at": t.isoformat()})
    elif "telegram" in actor:
        out.append({"rowType": "profile", "channelUsername": run_input["channels"][0], "subscribers": 30000})
        kws = run_input["keywords"]
        for i, t in enumerate(times[::5]):
            out.append({"rowType": "message", "channelUsername": run_input["channels"][0], "messageId": i,
                        "date": t.isoformat(), "text": f"{kws[i % len(kws)]} 급등 rally {i}", "views": 900, "totalReactions": 4})
    return out


def test_live_branch_runs_with_canned_payloads(monkeypatch, tmp_path):
    s = load_settings()
    s.data_dir, s.output_dir = tmp_path / "data", tmp_path / "out"
    s.data_dir.mkdir(); s.output_dir.mkdir()
    hourly, index_bars, daily, _, _ = demo.generate(s, NOW)

    monkeypatch.setenv("APIFY_TOKEN", "test")
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    monkeypatch.setattr("crowdpulse.apify.ApifyClient.run_actor", fake_actor)
    monkeypatch.setattr("crowdpulse.prices.fetch_prices", lambda settings, now: (hourly, index_bars, daily))

    r = pipeline.run(s, mode="live", now=NOW)
    assert set(r.posts["source"]) == {"naver", "lihkg", "telegram"}
    assert set(r.posts["exchange"]) == {"HK", "KR"}
    assert r.posts["created_at"].dt.tz is not None
    assert len(r.preds) > 50 and len(r.forecast) == 10
    assert (s.output_dir / "forecast_log.csv").exists()
