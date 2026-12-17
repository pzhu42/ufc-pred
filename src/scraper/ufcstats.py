import argparse
import hashlib
import logging
import re
import time
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.ufcstats.com"
EVENTS_URL = f"{BASE_URL}/statistics/events/completed?page=all"
OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "fights.csv"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)

log = logging.getLogger(__name__)


class UFCStatsClient:
    def __init__(self, delay: float = 1.0):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

    def get(self, url: str) -> BeautifulSoup:
        resp = self._fetch(url)
        if "Checking your browser" in resp.text:
            self._solve_challenge(resp.text)
            resp = self._fetch(url)
        return BeautifulSoup(resp.text, "lxml")

    def _fetch(self, url: str) -> requests.Response:
        time.sleep(self.delay)
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return resp

    def _solve_challenge(self, html: str) -> None:
        nonce = re.search(r'nonce="([^"]+)"', html).group(1)
        target = re.search(r'target="([^"]*)"', html).group(1)
        n = 0
        while not hashlib.sha256(f"{nonce}:{n}".encode()).hexdigest().startswith(target):
            n += 1
        resp = self.session.post(f"{BASE_URL}/__c", data={"nonce": nonce, "n": n}, timeout=30)
        resp.raise_for_status()
        log.info("Solved bot challenge (n=%d)", n)


def _text(el) -> str:
    return " ".join(el.get_text(" ", strip=True).split()) if el else ""


def _parse_date(raw: str) -> date:
    return datetime.strptime(raw, "%B %d, %Y").date()


def get_event_links(client: UFCStatsClient, limit: int | None = None) -> list[str]:
    soup = client.get(EVENTS_URL)
    today = date.today()
    links = []
    for row in soup.select("tr.b-statistics__table-row"):
        link = row.select_one("a.b-link")
        date_el = row.select_one("span.b-statistics__date")
        if not link or not date_el or _parse_date(_text(date_el)) >= today:
            continue
        links.append(urljoin(BASE_URL, link["href"]))
        if limit and len(links) >= limit:
            break
    return links


def parse_event(soup: BeautifulSoup) -> dict:
    info = {}
    for item in soup.select("li.b-list__box-list-item"):
        label = item.select_one("i.b-list__box-item-title")
        key = _text(label).rstrip(":").lower()
        label.extract()
        info[key] = _text(item)
    return {
        "event_name": _text(soup.select_one("span.b-content__title-highlight")),
        "event_date": _parse_date(info["date"]).isoformat(),
        "location": info.get("location", ""),
    }


def parse_bout(row) -> dict | None:
    cols = row.select("td")
    if len(cols) < 10:
        return None

    fighters = [_text(p) for p in cols[1].select("p")]
    flag = _text(cols[0]).lower()
    if not flag or len(fighters) != 2:
        return None

    weight_class = cols[6].select_one("p")
    return {
        "fighter_1": fighters[0],
        "fighter_2": fighters[1],
        "winner": fighters[0] if flag == "win" else ("Draw" if flag == "draw" else "NC"),
        "weight_class": next(weight_class.stripped_strings, "") if weight_class else "",
        "method": _text(cols[7].select_one("p")),
        "round": _text(cols[8]),
        "time": _text(cols[9]),
        "fight_url": urljoin(BASE_URL, row.get("data-href", "")),
    }


def scrape_event(client: UFCStatsClient, url: str) -> list[dict]:
    soup = client.get(url)
    event = parse_event(soup)
    bouts = [parse_bout(row) for row in soup.select("tbody tr.b-fight-details__table-row")]
    return [{**event, **bout} for bout in bouts if bout]


def scrape(limit: int | None = None, delay: float = 1.0, output: Path = OUTPUT_PATH) -> pd.DataFrame:
    client = UFCStatsClient(delay=delay)
    links = get_event_links(client, limit)
    log.info("Found %d completed events", len(links))

    rows = []
    for i, url in enumerate(links, 1):
        try:
            bouts = scrape_event(client, url)
        except Exception:
            log.exception("Failed to scrape %s", url)
            continue
        rows.extend(bouts)
        log.info("[%d/%d] %s: %d bouts", i, len(links), bouts[0]["event_name"] if bouts else url, len(bouts))

    df = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    log.info("Saved %d bouts to %s", len(df), output)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape completed UFC bout results from ufcstats.com")
    parser.add_argument("--limit", type=int, default=None, help="only scrape the N most recent events")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds to wait between requests")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    scrape(limit=args.limit, delay=args.delay, output=args.output)


if __name__ == "__main__":
    main()
