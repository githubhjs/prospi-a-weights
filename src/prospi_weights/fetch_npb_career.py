"""Fetch career season tables for OB/TS cards: python3 -m prospi_weights.fetch_npb_career.

Requests are sequential, paused, retried, and cached under data/raw/npb_career.
Ambiguous names retain every candidate; no team/year heuristic selects an ID.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CACHE = RAW / "npb_career"
INDEX = "https://npb.jp/bis/players/all/"
PAUSE = 0.6
session = requests.Session()
session.headers.update({"User-Agent": "prospi-a-weights research script (contact: github.com/githubhjs)"})


def norm(name: str) -> str:
    return re.sub(r"[\s　*+＊]+", "", unicodedata.normalize("NFKC", str(name)))


def surname_key(name: str) -> str:
    return re.sub(r"^[A-Za-z]\.", "", norm(name))


def get(url: str, cache: Path) -> str:
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    error = ""
    for attempt in range(4):
        try:
            response = session.get(url, timeout=30)
            if response.status_code == 200:
                response.encoding = "utf-8"
                html = response.text
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(html, encoding="utf-8")
                return html
            error = f"HTTP {response.status_code}"
            if response.status_code == 404:
                raise RuntimeError(f"missing required page: {url} (HTTP 404)")
        except requests.RequestException as exc:
            error = str(exc)
        finally:
            time.sleep(PAUSE)
        if attempt < 3:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}: {error}")


def index_urls(html: str) -> list[str]:
    urls = []
    for link in BeautifulSoup(html, "lxml").select("a[href]"):
        url = urljoin(INDEX, link["href"])
        parsed = urlparse(url)
        if (parsed.netloc == "npb.jp" and
                re.fullmatch(r"/bis/players/all/index_[a-z]+\.html", parsed.path)):
            url = "https://npb.jp" + parsed.path
            if url not in urls:
                urls.append(url)
    if not urls:
        raise ValueError("no kana index links on the player index top page")
    return urls


def parse_index(html: str) -> dict[str, list[dict[str, str]]]:
    index: dict[str, list[dict[str, str]]] = {}
    soup = BeautifulSoup(html, "lxml")
    for link in soup.select("a[href]"):
        match = re.fullmatch(r"/bis/players/(\d+)\.html", urlparse(urljoin(INDEX, link["href"])).path)
        name = link.select_one("dd.name")
        if match is None or name is None:
            continue
        note = link.select_one("dd.note")
        candidate = {"player_id": match[1], "name": name.get_text(strip=True),
                     "note": note.get_text(" ", strip=True) if note else ""}
        candidates = index.setdefault(norm(candidate["name"]), [])
        if candidate not in candidates:
            candidates.append(candidate)
    return index


def match_candidates(name: str, index: dict[str, list[dict[str, str]]]) -> list[dict[str, str]]:
    # Include surname collisions even when one candidate is an exact match.
    candidates = {}
    for key, entries in index.items():
        if key == norm(name) or surname_key(key) == surname_key(name):
            for entry in entries:
                candidates[entry["player_id"]] = entry
    return [candidates[key] for key in sorted(candidates)]


def parse(html: str) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = {"bat": [], "pit": []}
    for table in BeautifulSoup(html, "lxml").find_all("table"):
        headers = []
        kind = None
        previous_year = ""
        year_span = 0
        for tr in table.find_all("tr"):
            cells = tr.find_all(["th", "td"], recursive=False)
            texts = [cell.get_text(strip=True) for cell in cells]
            clean = [norm(t).replace("|", "ー") for t in texts]
            if clean[:2] == ["年度", "所属球団"]:
                headers = []
                for cell, text in zip(cells, clean):
                    headers.append(text)
                    headers.extend([""] * (int(cell.get("colspan", 1)) - 1))
                kind = "pit" if "登板" in headers else "bat" if "打数" in headers else None
                previous_year, year_span = "", 0
                continue
            if kind is None or not texts:
                continue
            if any("通算" in t or "合計" in t for t in clean[:2]):
                previous_year, year_span = "", 0
                continue
            if year_span and not re.fullmatch(r"\d{4}", clean[0]):
                texts.insert(0, previous_year)
                year_span -= 1
            elif re.fullmatch(r"\d{4}", clean[0]):
                previous_year = clean[0]
                year_span = int(cells[0].get("rowspan", 1)) - 1
            elif not clean[0] and previous_year:
                texts[0] = previous_year
            else:
                continue
            if len(texts) != len(headers):
                continue  # footnote or note rows inside the table
            head = headers[:]
            if "投球回" in head:
                j = head.index("投球回")
                if j + 1 < len(head) and head[j + 1] == "":
                    texts[j] = texts[j] + texts[j + 1]
                    del texts[j + 1]
                    del head[j + 1]
            row = dict(zip(head, texts))
            row.pop("", None)
            row["year"] = norm(row.pop("年度"))
            row["team"] = row.pop("所属球団")
            result[kind].append(row)
    return result


def read_cards() -> list[dict[str, str]]:
    unique = {}
    for filename in ("batters.csv", "pitchers.csv"):
        with (ROOT / "data" / "processed" / filename).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row["group"] in ("OB", "TS"):
                    key = (row["name"], row["kind"], row["group"])
                    unique[key] = dict(zip(("name", "kind", "group"), key))
    return [unique[key] for key in sorted(unique)]


def write_csv(path: Path, rows: list[dict[str, str]], leading: list[str]) -> None:
    columns = leading[:]
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    cards = read_cards()
    index: dict[str, list[dict[str, str]]] = {}
    urls = index_urls(get(INDEX, CACHE / "index.html"))
    for i, url in enumerate(urls, 1):
        entries = parse_index(get(url, CACHE / Path(urlparse(url).path).name))
        if not entries:
            raise ValueError(f"no players parsed from {url}; refusing incomplete coverage")
        for key, candidates in entries.items():
            for candidate in candidates:
                if candidate not in index.setdefault(key, []):
                    index[key].append(candidate)
        print(f"index {i}/{len(urls)}: {len(index)} names", flush=True)
    matches = []
    players = {}
    for card in cards:
        candidates = match_candidates(card["name"], index)
        status = "not_found" if not candidates else "matched" if len(candidates) == 1 else "ambiguous"
        matches.append({**card, "status": status,
                        "candidate_ids": ";".join(c["player_id"] for c in candidates),
                        "first_game_year_notes": json.dumps({c["player_id"]: c["note"] for c in candidates}, ensure_ascii=False)})
        for candidate in candidates:
            players[candidate["player_id"]] = norm(candidate["name"])
    records: dict[str, list[dict[str, str]]] = {"bat": [], "pit": []}
    for i, (player_id, name_key) in enumerate(sorted(players.items()), 1):
        url = f"https://npb.jp/bis/players/{player_id}.html"
        parsed = parse(get(url, CACHE / f"{player_id}.html"))
        if not any(parsed.values()):
            print(f"no career rows parsed from {url}", flush=True)
            continue
        for kind, rows in parsed.items():
            records[kind].extend({"player_id": player_id, "name_key": name_key, **row} for row in rows)
        if i % 25 == 0 or i == len(players):
            print(f"players {i}/{len(players)}", flush=True)
    for kind in records:
        write_csv(RAW / f"npb_career_{kind}.csv", records[kind], ["player_id", "name_key", "year", "team"])
    write_csv(RAW / "npb_career_matches.csv", matches,
              ["name", "kind", "group", "status", "candidate_ids", "first_game_year_notes"])
    for group in ("OB", "TS", "OB+TS"):
        counts = {status: len({norm(r["name"]) for r in matches
                              if (group == "OB+TS" or r["group"] == group) and r["status"] == status})
                  for status in ("matched", "ambiguous", "not_found")}
        print(f"{group} distinct names: {counts}", flush=True)
    missing = sorted({r["name"] for r in matches if r["status"] == "not_found"})
    print("First 25 not_found names: " + ", ".join(missing[:25]), flush=True)
    print(f"Career rows: bat={len(records['bat'])}, pit={len(records['pit'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
