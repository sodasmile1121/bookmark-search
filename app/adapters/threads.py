"""Threads adapter: turn one scraped post (sent by the browser extension or read from an export file) into raw_posts columns.

The raw layer only stores things as-is; cleaning boxText, parsing engagement counts, etc. belong to the derived layer.
"""
import re
from datetime import datetime

SOURCE = "threads"
_CODE = re.compile(r"[A-Za-z0-9_-]{5,32}")
_URL_PREFIX = "https://www.threads.com/"
MAX_FIELD_CHARS = 100_000  # per-field size cap, to reject abnormally large payloads


def to_row(item: dict) -> dict:
    """Validate one item and turn it into raw_posts columns. Every problem is a ValueError, which the importers count
    as an invalid item; anything else would escape as a crash (or an HTTP 500) on one bad item."""
    if not isinstance(item, dict):
        raise ValueError(f"Item is not an object: {str(item)[:60]!r}")
    code, url, scraped = item.get("code"), item.get("url"), item.get("scrapedAt")
    if not (code and url and scraped):
        raise ValueError(f"Missing code/url/scrapedAt: {url or item!r:.80}")
    if not isinstance(scraped, str):
        raise ValueError(f"scrapedAt must be an ISO timestamp string: {str(scraped)[:40]!r}")
    if not (isinstance(code, str) and _CODE.fullmatch(code)):
        raise ValueError(f"Invalid post code format: {str(code)[:40]!r}")
    if not (isinstance(url, str) and url.startswith(_URL_PREFIX)):
        raise ValueError(f"url does not start with {_URL_PREFIX}: {str(url)[:60]!r}")
    if any(isinstance(v, str) and len(v) > MAX_FIELD_CHARS for v in item.values()):
        raise ValueError("Field too long")
    return {
        "source": SOURCE,
        "external_id": code,
        "url": url,
        "payload": item,  # keep the whole item as-is
        "scraped_at": datetime.fromisoformat(scraped.replace("Z", "+00:00")),
    }
