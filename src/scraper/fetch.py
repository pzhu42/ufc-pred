import gzip
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

from .urls import BASE_URL, canonical_url

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "html"
USER_AGENT = "ufc-pred/0.1 (personal research scraper; +https://github.com/pzhu42/ufc-pred)"
RETRY_STATUSES = {429, 500, 502, 503, 504}
MIN_DELAY = 1.0

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Page:
    url: str
    html: str
    fetched_at: str


class UFCStatsClient:
    """Rate-limited HTTP client for ufcstats.com with retries and an on-disk HTML cache."""

    def __init__(
        self,
        delay: float = MIN_DELAY,
        cache_dir: Path = CACHE_DIR,
        refresh: bool = False,
        max_retries: int = 3,
        backoff: float = 2.0,
    ):
        if delay < MIN_DELAY:
            raise ValueError(f"delay must be at least {MIN_DELAY}s")
        self.delay = delay
        self.cache_dir = cache_dir
        self.refresh = refresh
        self.max_retries = max_retries
        self.backoff = backoff
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last_request = 0.0

    def get(self, url: str, use_cache: bool = True, is_final: Callable[[str], bool] | None = None) -> Page:
        """Return the page for `url`, served from cache unless `use_cache` is off or the client was built with refresh.

        If `is_final` returns False for a page's HTML, the page is never served from or written to the cache.
        """
        url = canonical_url(url)
        if use_cache and not self.refresh and (page := self._read_cache(url)):
            if is_final is None or is_final(page.html):
                return page
            log.info("Cached copy of %s is incomplete, refetching", url)

        html = self._request("GET", url).text
        if "Checking your browser" in html:
            self._solve_challenge(html)
            html = self._request("GET", url).text
            if "Checking your browser" in html:
                raise RuntimeError(f"Bot challenge not cleared for {url}")

        page = Page(url=url, html=html, fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        if use_cache and (is_final is None or is_final(html)):
            self._write_cache(page)
        elif use_cache:
            log.info("Not caching incomplete page %s", url)
        return page

    def _request(self, method: str, url: str, **kwargs) -> requests.Response:
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                resp = self.session.request(method, url, timeout=30, **kwargs)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == self.max_retries:
                    raise
                log.warning("%s %s failed (%s), retrying", method, url, exc)
            else:
                if resp.status_code not in RETRY_STATUSES or attempt == self.max_retries:
                    resp.raise_for_status()
                    return resp
                log.warning("%s %s returned %d, retrying", method, url, resp.status_code)
            time.sleep(self.backoff * 2**attempt)
        raise AssertionError("unreachable")

    def _throttle(self) -> None:
        wait = self.delay - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _solve_challenge(self, html: str) -> None:
        nonce = re.search(r'nonce="([^"]+)"', html).group(1)
        target = re.search(r'target="([^"]*)"', html).group(1)
        n = 0
        while not hashlib.sha256(f"{nonce}:{n}".encode()).hexdigest().startswith(target):
            n += 1
        self._request("POST", f"{BASE_URL}/__c", data={"nonce": nonce, "n": n})
        log.info("Solved bot challenge (n=%d)", n)

    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()}.json.gz"

    def _read_cache(self, url: str) -> Page | None:
        path = self._cache_path(url)
        if not path.exists():
            return None
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return Page(**json.load(f))

    def _write_cache(self, page: Page) -> None:
        path = self._cache_path(page.url)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(page.__dict__, f)
        tmp.replace(path)
