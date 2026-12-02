"""Fetch NPB first-team (ichi-gun) individual season stats from npb.jp/bis.

One request at a time with a pause and an on-disk cache (data/raw/npb, git-ignored).
Output: data/raw/npb_bat.csv and data/raw/npb_pit.csv with one row per
player x team x season, Japanese column names as published.
"""
from __future__ import annotations

import csv
import sys
import unicodedata
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "npb"
YEARS = list(range(2020, 2027))
TEAMS = {  # npb.jp page code -> single-letter name used by the rakda3 database
    "g": "巨", "t": "神", "db": "De", "c": "広", "s": "ヤ", "d": "中",
    "h": "ソ", "f": "日", "m": "ロ", "e": "楽", "l": "西", "b": "オ",
}
PAUSE = 0.6
session = requests.Session()
session.headers.update({"User-Agent": "prospi-a-weights research script (contact: github.com/githubhjs)"})


def get(url: str, cache: Path) -> str:
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    for attempt in range(4):
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                r.encoding = "utf-8"
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(r.text, encoding="utf-8")
                time.sleep(PAUSE)
                return r.text
            if r.status_code == 404:
                return ""
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def parse(html: str) -> tuple[list[str], list[list[str]]]:
    soup = BeautifulSoup(html, "lxml")
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) < 3:
            continue
        def squash(text: str) -> str:
            t = unicodedata.normalize("NFKC", "".join(text.split())).replace("|", "ー")
            return "選手" if t in ("選手", "投手") else t

        hi = idx = None
        for i, tr in enumerate(rows):
            texts = [squash(c.get_text()) for c in tr.find_all(["th", "td"])]
            if "選手" in texts:
                hi, idx = i, texts.index("選手")
                break
        if hi is None:
            continue
        full = [squash(c.get_text()) for c in rows[hi].find_all(["th", "td"])]
        head = full[idx:]
        body = []
        for tr in rows[hi + 1:]:
            cells = [c.get_text(strip=True) for c in tr.find_all(["th", "td"])]
            if len(cells) == len(full):
                body.append(cells[idx:])
        if "投球回" in head:
            j = head.index("投球回")
            if j + 1 < len(head) and head[j + 1] == "":
                # older pages print innings as "62" and ".2" in two cells
                head = head[: j + 1] + head[j + 2:]
                body = [r[:j] + [r[j] + r[j + 1]] + r[j + 2:] for r in body]
        return head, body
    return [], []


def main() -> int:
    for kind, prefix, out in (("bat", "idb1", "npb_bat.csv"), ("pit", "idp1", "npb_pit.csv")):
        columns: list[str] = []
        records: list[dict[str, str]] = []
        for year in YEARS:
            for code, team in TEAMS.items():
                url = f"https://npb.jp/bis/{year}/stats/{prefix}_{code}.html"
                html = get(url, RAW / f"{year}_{prefix}_{code}.html")
                head, body = parse(html)
                if not head:
                    print(f"no table: {url}", flush=True)
                    continue
                for h in head:
                    if h not in columns:
                        columns.append(h)
                for cells in body:
                    row = dict(zip(head, cells))
                    row.update({"year": str(year), "team": team})
                    records.append(row)
            print(f"{kind} {year}: {len(records)} rows so far", flush=True)
        with (ROOT / "data" / "raw" / out).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["year", "team"] + columns)
            w.writeheader()
            w.writerows(records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
