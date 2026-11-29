"""Retail-trader sentiment lexicon for Korean, Cantonese/Chinese and English.

Off-the-shelf sentiment models are trained on product reviews and news.
They don't know that 떡상 means "rocketing", that 坐艇 means you're stuck
holding a losing position, or that 설거지 ("doing the dishes") means
insiders dumping shares on retail. This lexicon is built from that
vocabulary. Weights run from about 0.5 (mild) to 2.0 (very strong).

Matching rules:
  * longest term wins, and its span is masked, so 創新高 is not also
    counted as 新高;
  * a negator right before a term flips it at 70% strength
    (唔會跌 "won't fall" reads mildly bullish, 안 오른다 mildly bearish);
  * score = raw / (|raw| + 2), which keeps it inside (-1, 1) and makes
    one strong word ≈ ±0.5 rather than ±1.
"""
from __future__ import annotations

import math
import re

KO = {
    # bullish
    "떡상": 2.0, "상한가": 2.0, "가즈아": 1.5, "풀매수": 1.5, "불기둥": 1.5, "폭등": 1.8,
    "급등": 1.5, "신고가": 1.5, "어닝서프라이즈": 1.8, "목표가 상향": 1.5, "목표주가 상향": 1.5,
    "호재": 1.5, "대박": 1.3, "저평가": 1.2, "저점매수": 1.2, "실적개선": 1.2, "추매": 1.0,
    "줍줍": 1.0, "반등": 1.0, "돌파": 1.0, "흑자": 1.0, "수혜": 1.0, "강세": 1.0, "오른다": 1.0,
    "오를": 0.8, "올라": 0.8, "상승": 0.8, "매수": 0.7, "양봉": 0.8, "익절": 0.8, "수익": 0.7,
    "외인 순매수": 1.0, "외국인 순매수": 1.0, "기관 순매수": 1.0, "바닥": 0.6, "기대": 0.5,
    "존버": 0.5, "홀딩": 0.5, "가자": 0.8, "상향": 0.6, "빨간불": 0.8,
    # bearish
    "떡락": -2.0, "하한가": -2.0, "폭망": -2.0, "상폐": -2.0, "폭락": -1.8, "어닝쇼크": -1.8,
    "반토막": -1.8, "급락": -1.5, "악재": -1.5, "설거지": -1.5, "개미지옥": -1.5, "목표가 하향": -1.5,
    "목표주가 하향": -1.5, "망했": -1.5, "망함": -1.5, "개잡주": -1.5, "손절": -1.2, "물렸": -1.2,
    "털렸": -1.2, "거품": -1.2, "고평가": -1.2, "끝났": -1.2, "물림": -1.0, "적자": -1.0,
    "공매도": -1.0, "약세": -1.0, "손실": -1.0, "손해": -1.0, "파란불": -1.0, "탈출": -1.0,
    "팔아": -1.0, "떨어": -1.0, "외인 순매도": -1.0, "외국인 순매도": -1.0, "기관 순매도": -1.0,
    "하락": -0.8, "매도": -0.7, "음봉": -0.8, "빠진다": -0.8, "하향": -0.6, "고점": -0.6, "빠지": -0.6,
}

ZH = {
    # bullish
    "爆升": 1.8, "創新高": 1.5, "创新高": 1.5, "勁升": 1.5, "狂升": 1.5, "起飛": 1.5, "利好": 1.5,
    "超預期": 1.5, "超预期": 1.5, "急升": 1.3, "看漲": 1.3, "睇升": 1.3, "看涨": 1.3, "大升": 1.2,
    "升穿": 1.2, "新高": 1.2, "抄底": 1.2, "撈底": 1.2, "增持": 1.2, "睇好": 1.2, "看好": 1.2,
    "發達": 1.2, "有肉食": 1.2, "估值吸引": 1.2, "業績好": 1.2, "反彈": 1.0, "反弹": 1.0, "見底": 1.0,
    "突破": 1.0, "上車": 1.0, "入貨": 1.0, "加注": 1.0, "賺錢": 1.0, "牛市": 1.0, "回購": 1.0,
    "回购": 1.0, "跑贏": 1.0, "好友": 0.8, "抽升": 1.0, "買入": 0.8, "买入": 0.8, "炒上": 1.0,
    "上升": 0.6, "上涨": 0.6, "上漲": 0.6, "衝": 0.6, "派息": 0.5, "揸住": 0.5, "賺": 0.6,
    # bearish
    "插水": -1.8, "暴跌": -1.8, "爆煲": -1.8, "盈警": -1.8, "跳水": -1.5, "勁跌": -1.5, "炒燶": -1.5,
    "割韭菜": -1.5, "利淡": -1.5, "利空": -1.5, "遜預期": -1.5, "不及預期": -1.5, "仆街": -1.5,
    "創新低": -1.5, "急跌": -1.3, "睇淡": -1.3, "看淡": -1.3, "看跌": -1.3, "睇跌": -1.3,
    "大跌": -1.2, "跌穿": -1.2, "破位": -1.2, "新低": -1.2, "坐艇": -1.2, "沽空": -1.2, "減持": -1.2,
    "减持": -1.2, "輸錢": -1.2, "蝕錢": -1.2, "泡沫": -1.2, "高估": -1.2, "業績差": -1.2,
    "頂唔順": -1.2, "走貨": -1.0, "淡友": -1.0, "熊市": -1.0, "止蝕": -1.0, "唔掂": -1.0, "韭菜": -1.0,
    "跑輸": -1.0, "走佬": -1.0, "散水": -1.0, "燶": -1.0, "蝕": -1.0, "落車": -0.8, "沽": -0.7,
    "下跌": -0.6, "下滑": -0.6, "跌": -0.5,
}

EN = {
    "skyrocket": 1.8, "record high": 1.5, "all-time high": 1.5, "beats estimates": 1.5, "beat estimates": 1.5,
    "upgrade": 1.3, "upgraded": 1.3, "surge": 1.3, "surges": 1.3, "soar": 1.3, "soars": 1.3, "rally": 1.1,
    "rallies": 1.1, "bullish": 1.3, "breakout": 1.0, "rebound": 1.0, "outperform": 1.0, "buyback": 1.0,
    "to the moon": 1.5, "moon": 0.8, "buy": 0.6, "long": 0.4, "gain": 0.7, "gains": 0.7, "jumps": 1.0,
    "strong": 0.6, "growth": 0.5, "raises guidance": 1.4, "beat": 0.8,
    "plunge": -1.6, "plunges": -1.6, "crash": -1.6, "tumble": -1.3, "tumbles": -1.3, "slump": -1.2,
    "downgrade": -1.3, "downgraded": -1.3, "bearish": -1.3, "misses estimates": -1.5, "miss": -0.8,
    "profit warning": -1.6, "cuts guidance": -1.4, "lawsuit": -1.0, "probe": -1.0, "investigation": -0.9,
    "fine": -0.5, "sell": -0.6, "short": -0.5, "drop": -0.8, "drops": -0.8, "falls": -0.8, "fall": -0.6,
    "loss": -0.8, "weak": -0.6, "slowdown": -0.8, "bagholder": -1.2, "dump": -1.0, "overvalued": -1.1,
}

EMOJI = {"🚀": 1.5, "📈": 1.0, "🔥": 0.6, "💰": 0.6, "🤑": 1.0, "🐂": 0.8,
         "📉": -1.0, "💀": -1.0, "😭": -0.8, "🩸": -1.2, "🐻": -0.8, "😱": -0.8}

NEG_KO = ["안 ", "못 ", "안", "못"]
NEG_ZH = ["唔會", "不會", "唔", "不", "冇", "沒", "没", "未", "無"]
NEG_EN = re.compile(r"\b(not|no|never|isn't|won't|don't|doesn't|can't|hardly)\b[\w\s']{0,12}$", re.I)
NEG_KO_AFTER = re.compile(r"^.{0,3}(지 않|지 못|지않|지못|긴 글렀)")

_TERMS = sorted(
    [(t, w, "ko") for t, w in KO.items()] + [(t, w, "zh") for t, w in ZH.items()]
    + [(t, w, "en") for t, w in EN.items()] + [(t, w, "emoji") for t, w in EMOJI.items()],
    key=lambda x: len(x[0]), reverse=True,
)
_EN_RE = {t: re.compile(rf"(?<![a-z]){re.escape(t)}(?![a-z])") for t, _, l in _TERMS if l == "en"}


def _negated(text: str, start: int, end: int, lang: str) -> bool:
    before = text[max(0, start - 4):start]
    if lang == "ko":
        return any(before.endswith(n) for n in NEG_KO) or bool(NEG_KO_AFTER.match(text[end:end + 8]))
    if lang == "zh":
        return any(before.endswith(n) for n in NEG_ZH)
    if lang == "en":
        return bool(NEG_EN.search(text[max(0, start - 30):start]))
    return False


def score_text(text: str) -> tuple[float, int]:
    """Returns (score in (-1, 1), number of sentiment terms matched)."""
    if not text:
        return 0.0, 0
    low = text.lower()
    taken = bytearray(len(low))
    raw, hits = 0.0, 0
    for term, w, lang in _TERMS:
        if lang == "en":
            spans = [(m.start(), m.end()) for m in _EN_RE[term].finditer(low)]
        else:
            spans, i = [], low.find(term)
            while i != -1:
                spans.append((i, i + len(term)))
                i = low.find(term, i + len(term))
        for s, e in spans:
            if any(taken[s:e]):
                continue
            taken[s:e] = b"\x01" * (e - s)
            raw += -0.7 * w if _negated(low, s, e, lang) else w
            hits += 1
    if hits == 0:
        return 0.0, 0
    return raw / (abs(raw) + 2.0), hits


def label(score: float, bull: float = 0.15, bear: float = -0.15) -> str:
    return "bullish" if score > bull else "bearish" if score < bear else "neutral"


def confidence(score: float, hits: int) -> float:
    """Rough 0..1 confidence: stronger score and more matched terms -> higher."""
    return float(min(1.0, abs(score) * (1 - math.exp(-hits / 2)) * 1.6))
