# -*- coding: utf-8 -*-
"""Talis Asset Management's own NAV pages — a second source for Thai fund NAVs.

The SEC Open API (`sec_thailand_provider`) is the primary source, but it does
not publish every registered fund. TLUS500RMF (Talis US Equity 500 RMF) is the
case that forced this: the SEC's profile endpoint resolves it to project
M1027_2568, registered 08 Dec 2025, while its NAV endpoint returns no rows at
all for any window, with SCBRM1 returning a full month over the same window
and the same key. Talis publishes the series itself, so that is where it is
read from.

One page carries everything:

    GET https://nav.talisam.co.th/index_NAV_Sum_Table.jsp
        ?p_fund_code=40052&p_lang=EN&start_fund=start_fund

`p_fund_code` is Talis's own numeric code, not the fund's abbreviation (the
site's fund list shows neither the abbreviation nor anything mappable to it),
and `start_fund` is the page's "Since Inception" button, which works as a plain
GET with no cookies. Without it the page shows only about three months.

The table is HTML, newest row first. Things a parser has to get right:

  * dates are day-first and NOT zero-padded — `8/12/2026` is 08 Dec 2026 —
    with Gregorian years on the English page;
  * numbers carry comma thousands separators;
  * Offer and Bid read `N/A` on the inception day;
  * the page footer is also `<tr><td>` rows (disclaimers), so a row counts only
    if its first cell is a date.

Scraping a web page is fragile by nature: if Talis changes the layout the
parser returns nothing rather than guessing, and the caller treats that as "no
NAVs" — the same as the SEC's empty answer — so a broken page leaves the last
stored NAVs in place instead of writing anything wrong.
"""

from __future__ import annotations

import html
import logging
import re
from datetime import date
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

TABLE_URL = "https://nav.talisam.co.th/index_NAV_Sum_Table.jsp"
DEFAULT_TIMEOUT = 30
# The site sits behind a CDN that turns away requests with no browser-like
# user agent; a plain one is enough, no cookies or session are needed.
USER_AGENT = "Mozilla/5.0 (Investa fund NAV sync)"

_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_CELL_RE = re.compile(r"<td\b[^>]*>(.*?)</td>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_DATE_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")


class TalisNavError(Exception):
    """Fetching a Talis NAV page failed."""


def _cell_text(raw: str) -> str:
    return " ".join(html.unescape(_TAG_RE.sub(" ", raw)).split())


def _number(text: str) -> Optional[float]:
    cleaned = text.replace(",", "").replace("+", "").strip()
    if not cleaned or cleaned.upper() == "N/A":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_date(text: str) -> Optional[date]:
    match = _DATE_RE.match(text)
    if not match:
        return None
    day, month, year = (int(g) for g in match.groups())
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_nav_table(page: str) -> List[Dict[str, Any]]:
    """NAV rows from a Talis NAV table page, oldest first.

    Each row is {date, nav, net_asset, offer, bid}; `nav` is the NAV per unit,
    the figure a holding is valued at. A row whose first cell is not a date, or
    whose NAV is missing or not positive, is skipped.
    """
    rows: Dict[str, Dict[str, Any]] = {}
    for row_html in _ROW_RE.findall(page):
        cells = [_cell_text(c) for c in _CELL_RE.findall(row_html)]
        if len(cells) < 2:
            continue
        nav_date = _parse_date(cells[0])
        if nav_date is None:
            continue
        nav = _number(cells[1])
        if nav is None or nav <= 0:
            continue
        rows[nav_date.isoformat()] = {
            "date": nav_date.isoformat(),
            "nav": nav,
            "net_asset": _number(cells[2]) if len(cells) > 2 else None,
            "offer": _number(cells[3]) if len(cells) > 3 else None,
            "bid": _number(cells[4]) if len(cells) > 4 else None,
        }
    return [rows[k] for k in sorted(rows)]


class TalisNavProvider:
    """Reads a Talis fund's full NAV history and filters it to a window.

    The whole history is one small page (about 250 rows a year), so a top-up
    reads it all rather than depending on the page's date-range form.
    """

    def __init__(self, timeout: int = DEFAULT_TIMEOUT):
        self.timeout = timeout
        self._session: Optional[requests.Session] = None

    def _get_page(self, talis_code: str) -> str:
        if self._session is None:
            self._session = requests.Session()
            self._session.headers["User-Agent"] = USER_AGENT
        params = {"p_fund_code": talis_code, "p_lang": "EN", "start_fund": "start_fund"}
        try:
            resp = self._session.get(TABLE_URL, params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise TalisNavError(f"request failed: {exc}") from exc
        if resp.status_code != 200:
            raise TalisNavError(f"HTTP {resp.status_code}")
        resp.encoding = resp.encoding or "utf-8"
        return resp.text

    def fetch_nav(
        self,
        talis_code: str,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> List[Dict[str, Any]]:
        rows = parse_nav_table(self._get_page(talis_code))
        if not rows:
            logger.warning(
                f"Talis NAV page for fund {talis_code} had no NAV rows; "
                "the page layout may have changed"
            )
        lo = start_date.isoformat() if start_date else ""
        hi = end_date.isoformat() if end_date else "9999-12-31"
        return [r for r in rows if lo <= r["date"] <= hi]


def main() -> int:
    import argparse
    import json
    from datetime import datetime

    parser = argparse.ArgumentParser(description="Talis NAV page reader")
    parser.add_argument("talis_code", help="Talis's numeric fund code, e.g. 40052")
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()

    def as_date(value: Optional[str]) -> Optional[date]:
        return datetime.strptime(value, "%Y-%m-%d").date() if value else None

    try:
        rows = TalisNavProvider().fetch_nav(
            args.talis_code, as_date(args.start), as_date(args.end)
        )
    except TalisNavError as exc:
        print(f"Talis NAV error: {exc}")
        return 1
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
