"""Minimal Apify REST client.

I call the REST API directly instead of the SDK so every request the
pipeline makes is visible in one file: start a run, poll it, read the
dataset. Raw results are cached to data/raw/ so re-running the analysis
never re-spends Apify credit.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import requests

log = logging.getLogger(__name__)
API = "https://api.apify.com/v2"
TERMINAL = {"SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"}


class ApifyError(RuntimeError):
    pass


class ApifyClient:
    def __init__(self, token: str, cache_dir: Path, timeout_s: int = 900):
        self.token = token
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"
        self.runs: list[dict] = []   # run log, written into the report for reproducibility

    def _cache_path(self, actor: str, run_input: dict) -> Path:
        key = hashlib.sha1(json.dumps([actor, run_input], sort_keys=True).encode()).hexdigest()[:12]
        return self.cache_dir / f"{actor.replace('/', '__')}__{key}.json"

    def run_actor(self, actor: str, run_input: dict, use_cache: bool = True) -> list[dict]:
        cache = self._cache_path(actor, run_input)
        if use_cache and cache.exists():
            log.info("apify cache hit  %s (%s)", actor, cache.name)
            payload = json.loads(cache.read_text(encoding="utf-8"))
            self.runs.append(payload["meta"])
            return payload["items"]

        actor_path = actor.replace("/", "~")
        log.info("apify start      %s", actor)
        r = self.session.post(f"{API}/acts/{actor_path}/runs", json=run_input, timeout=60)
        if r.status_code >= 400:
            raise ApifyError(f"{actor}: could not start run ({r.status_code}): {r.text[:300]}")
        run = r.json()["data"]

        started = time.time()
        while run["status"] not in TERMINAL:
            if time.time() - started > self.timeout_s:
                raise ApifyError(f"{actor}: run {run['id']} still {run['status']} after {self.timeout_s}s")
            time.sleep(5)
            run = self.session.get(f"{API}/actor-runs/{run['id']}", timeout=60).json()["data"]

        if run["status"] != "SUCCEEDED":
            raise ApifyError(f"{actor}: run {run['id']} ended {run['status']}")

        items, offset = [], 0
        while True:
            page = self.session.get(
                f"{API}/datasets/{run['defaultDatasetId']}/items",
                params={"clean": "true", "format": "json", "offset": offset, "limit": 1000},
                timeout=120,
            ).json()
            items.extend(page)
            if len(page) < 1000:
                break
            offset += 1000

        meta = {
            "actor": actor, "run_id": run["id"], "dataset_id": run["defaultDatasetId"],
            "items": len(items), "started_at": run.get("startedAt"),
            "usage_usd": run.get("usageTotalUsd"), "input": run_input,
        }
        self.runs.append(meta)
        cache.write_text(json.dumps({"meta": meta, "items": items}, ensure_ascii=False), encoding="utf-8")
        log.info("apify done       %s -> %d items in %.0fs", actor, len(items), time.time() - started)
        return items
