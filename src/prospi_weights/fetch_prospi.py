"""Fetch card ratings from the public fan database prospi-a.rakda3.net.

Polite by design: one request at a time, a pause between requests, an on-disk
cache (data/raw/prospi, git-ignored) so a re-run never hits the site twice for
the same page. Output: data/raw/prospi_cards.csv (git-ignored; see README for
why raw tables are not redistributed).
"""
from __future__ import annotations

import csv
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://prospi-a.rakda3.net"
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "prospi"
OUT = ROOT / "data" / "raw" / "prospi_cards.csv"
PAUSE = 0.6
HEADERS = {"User-Agent": "prospi-a-weights research script (contact: github.com/githubhjs)"}
SERIES = ["2024S1", "2024S2", "2025S1", "2025S2", "2026S1", "2026S2"]

session = requests.Session()
session.headers.update(HEADERS)


def get(url: str, cache: Path) -> str:
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    for attempt in range(4):
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(r.text, encoding="utf-8")
                time.sleep(PAUSE)
                return r.text
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def cell_value(td) -> int | None:
    m = re.search(r"(\d+)\s*$", td.get_text(" ", strip=True))
    return int(m.group(1)) if m else None


def list_rows(kind: str, series: str) -> list[dict]:
    """kind is 'batter' or 'pitcher'. Returns one dict per card in the series."""
    rows: list[dict] = []
    page = 0
    total = None
    while True:
        url = f"{BASE}/{kind}-list?series={series}&page={page}"
        html = get(url, RAW / "list" / f"{kind}_{series}_{page}.html")
        soup = BeautifulSoup(html, "lxml")
        if total is None:
            m = re.search(r"該当\s*(\d+)\s*件", soup.get_text(" "))
            total = int(m.group(1)) if m else 0
        table = soup.find("table", class_="player-list")
        found = 0
        if table:
            for tr in table.find_all("tr"):
                a = tr.find("a", href=re.compile(r"^/player/\d+"))
                tds = tr.find_all("td")
                if not a or len(tds) < 8:
                    continue
                found += 1
                pid = int(a["href"].split("/")[-1])
                series_cell = tds[3]
                parts = [s.strip() for s in series_cell.get_text("\n").split("\n") if s.strip()]
                rows.append(
                    {
                        "card_id": pid,
                        "name": a.get("title", a.get_text(strip=True)),
                        "team": tds[1].get_text(strip=True),
                        "pos": tds[2].get_text(strip=True),
                        "series": parts[0] if parts else series,
                        "label": parts[1] if len(parts) > 1 else "",
                        "released": series_cell.get("title", ""),
                        "max_a": cell_value(tds[4]),
                        "max_b": cell_value(tds[5]),
                        "max_c": cell_value(tds[6]),
                    }
                )
        if found == 0 or len(rows) >= (total or 0):
            break
        page += 1
    return rows


LV_RE = re.compile(r"(?<![\d])0\s+(\d+)\s+[A-S]\s+(\d+)\s+[A-S]\s+(\d+)\s+[A-S]")


def player_page(pid: int, kind: str) -> dict:
    html = get(f"{BASE}/player/{pid}", RAW / "player" / f"{pid}.html")
    text = BeautifulSoup(html, "lxml").get_text(" ", strip=True)
    out: dict = {}
    i = text.find("特訓Lv別ステータス")
    m = LV_RE.search(text[i:]) if i >= 0 else None
    if m:
        out["lv0_a"], out["lv0_b"], out["lv0_c"] = map(int, m.groups())
    hand = re.search(r"([右左両])投([右左両])打", text)
    if hand:
        out["throws"], out["bats"] = hand.groups()
    if kind == "pitcher":
        v = re.search(r"ストレート\s+[A-S]\s+(\d{3})km/h", text)
        if v:
            out["velocity"] = int(v.group(1))
    return out


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "kind", "card_id", "name", "team", "pos", "series", "label", "released",
        "max_a", "max_b", "max_c", "lv0_a", "lv0_b", "lv0_c", "throws", "bats", "velocity",
    ]
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for kind in ("batter", "pitcher"):
            for series in SERIES:
                rows = list_rows(kind, series)
                print(f"{kind} {series}: {len(rows)} cards", flush=True)
                for row in rows:
                    row.update(player_page(row["card_id"], kind))
                    row["kind"] = kind
                    w.writerow({k: row.get(k, "") for k in fields})
                fh.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
