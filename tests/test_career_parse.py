"""Offline regression checks; run with python3 tests/test_career_parse.py."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prospi_weights.fetch_npb_career import (
    index_urls,
    match_candidates,
    norm,
    parse,
    parse_index,
    surname_key,
)


BAT = """
<table><tr><th>年度</th><th>所属球団</th><th>試合</th><th>打席</th>
<th>打数</th><th>安打</th><th>本塁打</th><th>打率</th></tr>
<tr><td>1979</td><td>阪神</td><td>100</td><td>400</td>
<td>350</td><td>105</td><td>20</td><td>.300</td></tr>
<tr><td>1980</td><td>阪神</td><td>40</td><td>150</td>
<td>140</td><td>42</td><td>8</td><td>.300</td></tr>
<tr><td></td><td>西武</td><td>50</td><td>200</td>
<td>180</td><td>54</td><td>10</td><td>.300</td></tr>
<tr><td>通算</td><td></td><td>190</td><td>750</td>
<td>670</td><td>201</td><td>38</td><td>.300</td></tr>
<tr><td>1980</td><td>合計</td><td>90</td><td>350</td>
<td>320</td><td>96</td><td>18</td><td>.300</td></tr></table>
"""

PIT = """
<table><tr><th>年度</th><th>所属球団</th><th>登板</th>
<th colspan="2">投球回</th><th>三振</th><th>自責点</th></tr>
<tr><td>1991</td><td>中日</td><td>30</td>
<td>62</td><td>.2</td><td>71</td><td>19</td></tr>
<tr><td>1992</td><td>中日</td><td>25</td>
<td>60</td><td></td><td>64</td><td>15</td></tr>
<tr><td colspan="2">通算</td><td>55</td>
<td>122</td><td>.2</td><td>135</td><td>34</td></tr></table>
"""

INDEX = """
<a href="/bis/players/12345678.html" class="player_unit_1 player_unit_2">
<dl><dd class="name">Ｃ．アーノルド</dd><dd class="note">1978年初出場</dd></dl></a>
<a href="/bis/players/23456789.html" class="player_unit_1">
<dl><dd class="name">アーノルド</dd><dd class="note">1985年初出場</dd></dl></a>
<a href="/bis/players/34567890.html" class="player_unit_1">
<dl><dd class="name">田淵　幸一</dd><dd class="note">1969年初出場</dd></dl></a>
<a href="/bis/players/45678901.html" class="player_unit_1">
<dl><dd class="name">田淵 幸一</dd><dd class="note">2000年初出場</dd></dl></a>
"""


class CareerParseTests(unittest.TestCase):
    def test_batting_and_trade_rows_drop_totals(self):
        rows = parse(BAT)["bat"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["year"], "1979")
        self.assertEqual(rows[0]["安打"], "105")
        self.assertEqual(rows[0]["打率"], ".300")
        self.assertEqual([(r["year"], r["team"]) for r in rows[1:]],
                         [("1980", "阪神"), ("1980", "西武")])

    def test_pitching_colspan_split_innings(self):
        rows = parse(PIT)["pit"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["投球回"], "62.2")
        self.assertEqual(rows[0]["三振"], "71")
        self.assertEqual(rows[0]["自責点"], "19")
        self.assertEqual(rows[1]["投球回"], "60")

    def test_pitching_empty_header_split_innings(self):
        html = PIT.replace('<th colspan="2">投球回</th>',
                           '<th>投球回</th><th></th>')
        self.assertEqual(parse(html)["pit"][0]["投球回"], "62.2")

    def test_both_tables_are_parsed(self):
        result = parse(BAT + PIT)
        self.assertEqual(len(result["bat"]), 3)
        self.assertEqual(len(result["pit"]), 2)

    def test_name_normalisation(self):
        self.assertEqual(norm("田淵　 幸一"), "田淵幸一")
        self.assertEqual(norm("Ｒ．マルティネス"), "R.マルティネス")
        self.assertEqual(surname_key("Ｒ． マルティネス"), "マルティネス")
        self.assertEqual(surname_key("田淵 幸一"), "田淵幸一")

    def test_index_preserves_notes_and_duplicate_names(self):
        index = parse_index(INDEX)
        self.assertEqual(index["C.アーノルド"][0]["player_id"], "12345678")
        self.assertEqual(index["C.アーノルド"][0]["note"], "1978年初出場")
        self.assertEqual(len(index["田淵幸一"]), 2)

    def test_matching_keeps_all_candidates(self):
        index = parse_index(INDEX)
        self.assertEqual({c["player_id"] for c in match_candidates("Ｃ．アーノルド", index)},
                         {"12345678", "23456789"})
        self.assertEqual({c["player_id"] for c in match_candidates("田淵 幸一", index)},
                         {"34567890", "45678901"})
        self.assertEqual(match_candidates("存在しない名前", index), [])

    def test_index_links_are_discovered_and_deduplicated(self):
        html = """<a href="index_a.html">あ</a><a href="index_i.html">い</a>
        <a href="/bis/players/all/index_a.html">あ</a>
        <a href="/bis/players/12345678.html">player</a>"""
        self.assertEqual(index_urls(html), [
            "https://npb.jp/bis/players/all/index_a.html",
            "https://npb.jp/bis/players/all/index_i.html",
        ])


if __name__ == "__main__":
    unittest.main()
