"""Join card ratings (Lv0, i.e. before any level-up training) with NPB season stats.

Reads data/raw/prospi_cards.csv, data/raw/npb_bat.csv, data/raw/npb_pit.csv and
writes data/processed/{batters,pitchers}.csv. One row per card; the season
stats of year (card_year - k) sit in columns suffixed _k for k = 0..5.
Counting stats are summed over teams when a player moved mid-year.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
LAGS = range(0, 6)

BAT_COLS = {
    "試合": "G", "打席": "PA", "打数": "AB", "安打": "H", "二塁打": "2B", "三塁打": "3B",
    "本塁打": "HR", "塁打": "TB", "盗塁": "SB", "盗塁刺": "CS", "犠打": "SH", "犠飛": "SF",
    "四球": "BB", "死球": "HBP", "三振": "SO", "併殺打": "GDP",
}
PIT_COLS = {
    "登板": "G", "完投": "CG", "打者": "BF", "投球回": "IP", "安打": "H", "本塁打": "HR",
    "四球": "BB", "死球": "HBP", "三振": "SO", "自責点": "ER", "セーブ": "SV", "ホールド": "HLD",
}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKC", str(name))
    s = re.sub(r"[\s　*+＊]+", "", s)
    return s


def surname_key(name: str) -> str:
    """Drop a leading initial such as 'R.' so foreign names can match across sources."""
    return re.sub(r"^[A-Za-z]\.", "", norm(name))


def ip_to_float(v: str) -> float:
    m = re.fullmatch(r"(\d+)(?:\.(\d))?", str(v).strip())
    if not m:
        return float("nan")
    return int(m.group(1)) + (int(m.group(2)) / 3 if m.group(2) else 0)


def load_npb(path: Path, cols: dict[str, str], pitcher: bool) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df["name_key"] = df["選手"].map(norm)
    df["sur_key"] = df["選手"].map(surname_key)
    keep = {}
    for jp, en in cols.items():
        if jp in df.columns:
            keep[en] = df[jp]
    num = pd.DataFrame(keep)
    if pitcher and "IP" in num:
        num["IP"] = num["IP"].map(ip_to_float)
    num = num.apply(pd.to_numeric, errors="coerce")
    out = pd.concat([df[["year", "team", "name_key", "sur_key"]], num], axis=1)
    out["year"] = out["year"].astype(int)
    return out


def season_table(stats: pd.DataFrame, key: str) -> pd.DataFrame:
    value_cols = [c for c in stats.columns if c not in ("year", "team", "name_key", "sur_key")]
    return stats.groupby(["year", key], as_index=False)[value_cols].sum()


def group_of(label: str) -> str:
    if not label:
        return "regular"
    if "TS" in label:
        return "TS"
    if label.startswith("SP(OB") or label.startswith("OB"):
        return "OB"
    return "other"


def join(cards: pd.DataFrame, stats: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    by_full = season_table(stats, "name_key").set_index(["name_key", "year"])
    by_sur = season_table(stats, "sur_key")
    sur_counts = stats.groupby("sur_key")["name_key"].nunique()
    unique_sur = set(sur_counts[sur_counts == 1].index)
    by_sur = by_sur[by_sur["sur_key"].isin(unique_sur)].set_index(["sur_key", "year"])
    rows = []
    for _, c in cards.iterrows():
        rec = c.to_dict()
        nk, sk = norm(c["name"]), surname_key(c["name"])
        for k in LAGS:
            y = int(c["card_year"]) - k
            src = None
            if (nk, y) in by_full.index:
                src = by_full.loc[(nk, y)]
            elif (sk, y) in by_sur.index:
                src = by_sur.loc[(sk, y)]
            for col in value_cols:
                rec[f"{col}_{k}"] = float(src[col]) if src is not None and col in src else 0.0
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cards = pd.read_csv(RAW / "prospi_cards.csv")
    cards["card_year"] = cards["series"].str[:4].astype(int)
    cards["half"] = cards["series"].str[4:]
    cards["group"] = cards["label"].fillna("").map(group_of)
    cards = cards.dropna(subset=["lv0_a", "lv0_b", "lv0_c"])
    cards = cards.rename(columns={"lv0_a": "y_a", "lv0_b": "y_b", "lv0_c": "y_c"})
    for kind, npb_file, cols, pitcher in (
        ("batter", "npb_bat.csv", BAT_COLS, False),
        ("pitcher", "npb_pit.csv", PIT_COLS, True),
    ):
        sub = cards[cards["kind"] == kind].copy()
        stats = load_npb(RAW / npb_file, cols, pitcher)
        panel = join(sub, stats, list(cols.values()))
        panel["matched_years"] = sum((panel[f"G_{k}"] > 0).astype(int) for k in LAGS)
        panel.to_csv(OUT / f"{kind}s.csv", index=False)
        print(kind, len(panel), "cards; with any NPB stats:", int((panel["matched_years"] > 0).sum()))


if __name__ == "__main__":
    main()
