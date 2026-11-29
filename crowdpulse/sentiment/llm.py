"""Optional LLM sentiment scorer (Claude, or any OpenAI-compatible API).

The lexicon is free and transparent but misses sarcasm ("great, another
-8% day 🙃"). When a key is present, posts are scored in batches of 40
by an LLM instructed to judge the *author's expected price direction*,
not general mood. Every answer is cached by text hash, so a re-run costs
nothing and results are reproducible.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path

import requests

log = logging.getLogger(__name__)

PROMPT = """You score retail-investor posts from Korean (Naver, Telegram) and Hong Kong \
(LIHKG, Telegram) stock forums. For each post, judge what the author expects the stock price \
to do next. Slang matters: 떡상/가즈아 = strongly up, 물렸다/설거지 = trapped / insiders dumping, \
坐艇 = stuck in a losing position, 上車 = buying in, 插水 = plunging. Sarcasm flips meaning.

Return ONLY a JSON array, one object per post, in order:
[{{"i": <index>, "score": <float -1 (very bearish) .. 1 (very bullish), 0 if no view>}}]

Posts:
{posts}"""


class LLMScorer:
    def __init__(self, cache_file: Path):
        self.cache_file = Path(cache_file)
        self.cache: dict[str, float] = {}
        if self.cache_file.exists():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.cache[rec["h"]] = rec["s"]
        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        self.openai_key = os.getenv("OPENAI_API_KEY")
        if not (self.anthropic_key or self.openai_key):
            raise RuntimeError("sentiment.engine=llm needs ANTHROPIC_API_KEY or OPENAI_API_KEY")

    @staticmethod
    def _h(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]

    def _complete(self, prompt: str) -> str:
        # Free tiers (Gemini, Groq) rate-limit hard: back off and retry on 429 / 5xx.
        for attempt in range(6):
            try:
                return self._call(prompt)
            except requests.HTTPError as exc:
                code = exc.response.status_code if exc.response is not None else 0
                if code not in (429, 500, 502, 503, 529) or attempt == 5:
                    raise
                wait = min(60, 5 * 2 ** attempt)
                log.info("LLM %s, retrying in %ss", code, wait)
                time.sleep(wait)

    def _call(self, prompt: str) -> str:
        if self.anthropic_key:
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": self.anthropic_key, "anthropic-version": "2023-06-01"},
                json={"model": os.getenv("LLM_MODEL", "claude-haiku-5-5"), "max_tokens": 2000,
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=120,
            )
            r.raise_for_status()
            return r.json()["content"][0]["text"]
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        r = requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {self.openai_key}"},
            json={"model": os.getenv("LLM_MODEL", "gpt-4o-mini"), "temperature": 0,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def score(self, texts: list[str], batch: int = 40) -> list[float | None]:
        todo = [(i, t) for i, t in enumerate(texts) if self._h(t) not in self.cache]
        with self.cache_file.open("a", encoding="utf-8") as fh:
            for k in range(0, len(todo), batch):
                chunk = todo[k:k + batch]
                listing = "\n".join(f"[{j}] {t[:300]}" for j, (_, t) in enumerate(chunk))
                try:
                    raw = self._complete(PROMPT.format(posts=listing))
                    arr = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
                except Exception as exc:  # keep going; unscored posts fall back to the lexicon
                    log.warning("LLM batch %d failed: %s", k // batch, exc)
                    continue
                for obj in arr:
                    j = int(obj.get("i", -1))
                    if 0 <= j < len(chunk):
                        s = max(-1.0, min(1.0, float(obj.get("score", 0))))
                        h = self._h(chunk[j][1])
                        self.cache[h] = s
                        fh.write(json.dumps({"h": h, "s": s}) + "\n")
                log.info("LLM scored %d/%d", min(k + batch, len(todo)), len(todo))
        return [self.cache.get(self._h(t)) for t in texts]
