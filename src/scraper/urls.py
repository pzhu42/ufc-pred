from urllib.parse import urljoin, urlsplit

BASE_URL = "https://www.ufcstats.com"
EVENTS_URL = f"{BASE_URL}/statistics/events/completed?page=all"


def canonical_url(url: str) -> str:
    """Normalise any ufcstats.com URL (relative, http, bare host) to the canonical https://www form."""
    parts = urlsplit(urljoin(BASE_URL, url))
    path = parts.path + (f"?{parts.query}" if parts.query else "")
    return BASE_URL + path
