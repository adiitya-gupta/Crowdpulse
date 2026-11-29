"""Source normalisers against payloads shaped like the actors' documented output."""
import pandas as pd

from crowdpulse.config import load_settings
from crowdpulse.sources import lihkg, naver, telegram

S = load_settings()
SINCE = pd.Timestamp("2026-11-17T00:00:00Z")


def test_naver_converts_kst_to_utc_and_drops_alerts():
    items = [
        {"type": "post", "stockCode": "005930", "postId": "1", "title": "떡상 가즈아", "text": "",
         "writtenAt": "2026-11-20T15:29:55+09:00", "author": "a", "views": 30, "likes": 2, "dislikes": 0,
         "isHolderVerified": True, "postType": "normal", "isCleanbotPassed": True, "url": "u"},
        {"type": "post", "stockCode": "005930", "postId": "2", "title": "가격 알림", "text": "",
         "writtenAt": "2026-11-20T15:30:00+09:00", "postType": "itemNewsPrice"},
        {"type": "notice", "code": "no_results"},
    ]
    df = naver.normalize(items, {"005930": "005930.KS"}, "KR")
    assert len(df) == 1
    assert df["created_at"].iloc[0] == pd.Timestamp("2026-11-20T06:29:55Z")
    assert bool(df["holder_verified"].iloc[0]) and df["weight"].iloc[0] > 1


def test_telegram_one_message_can_count_for_two_tickers():
    items = [
        {"rowType": "profile", "channelUsername": "KoreaIB", "subscribers": 52000},
        {"rowType": "message", "channelUsername": "KoreaIB", "messageId": 9, "date": "2026-11-21T01:00:00+00:00",
         "text": "삼성전자 하이닉스 동반 급등", "views": 4000, "totalReactions": 12, "url": "t"},
        {"rowType": "message", "channelUsername": "KoreaIB", "messageId": 10, "date": "2026-11-21T02:00:00+00:00",
         "text": "unrelated macro note", "views": 10},
    ]
    df = telegram.normalize(items, S.exchanges["KR"], SINCE)
    assert set(df["ticker"]) == {"005930.KS", "000660.KS"}
    assert (df["author_followers"] == 52000).all()


def test_lihkg_replies_inherit_thread_ticker():
    threads = [{"thread_id": 77, "title": "騰訊業績", "content": "大家點睇", "author": "x", "like_count": 5,
                "dislike_count": 1, "reply_count": 40, "created_at": "2026-11-20T02:00:00Z",
                "thread_url": "https://lihkg.com/thread/77", "source_query": "騰訊"}]
    replies = [{"reply_id": "77-2", "thread_id": 77, "floor": 2, "own_text": "跌到坐艇", "like_count": 3,
                "dislike_count": 0, "created_at": "2026-11-20T03:00:00Z", "author": "y"},
               {"reply_id": "77-3", "thread_id": 77, "floor": 3, "own_text": "阿里仲慘", "like_count": 1,
                "dislike_count": 0, "created_at": "2026-11-20T03:05:00Z", "author": "z"}]
    terms = {"騰訊": "0700.HK"}
    df = lihkg.normalize(threads, replies, S.exchanges["HK"], terms, SINCE)
    by_id = df.set_index("post_id")["ticker"].to_dict()
    assert by_id["lihkg:t77"] == "0700.HK"
    assert by_id["lihkg:r77-2"] == "0700.HK"     # inherits the thread's stock
    assert by_id["lihkg:r77-3"] == "9988.HK"     # names a different stock explicitly
