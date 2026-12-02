# prospi-a-weights

**《プロスピA》（職棒野球魂A）球員數值是用「幾年、怎樣的權重」算出來的？**
用 NPB 官方實際成績，反推遊戲卡片的 Meet／Power／走力（打者）與 球威／制球／スタミナ（投手）背後的多年度加權。

*English one-liner: we regress Prospi A card ratings on real NPB season stats (2020–2026) to estimate how many seasons are used and with what weights.*

> 非官方、非營利的統計研究。與 KONAMI、NPB 無關。遊戲數值來自玩家站 [prospi-a.rakda3.net](https://prospi-a.rakda3.net/)，實際成績來自 [npb.jp](https://npb.jp/bis/)。原始抓取資料不放進本 repo（見下方「資料」）。

## 結論（現役球員）

1. **是 4 季加權，而且最近一季最重**，與直覺一致。
   - 窗口從 1 季拉長到 4 季，交叉驗證誤差明顯下降；**第 5 季沒有顯著幫助**（配對 bootstrap 的 95% CI 跨過 0）。
   - 打者 Meet：4 季比 3 季好（CI 不含 0），5 季不比 4 季好。投手制球同樣。
2. **權重大約是「4-3-2-1」型的遞減**（新 → 舊）。取「過去 4 季都有充足出賽」的球員（不需要處理缺季），自由估計的權重為：

   | 能力 | 最新 | -1 | -2 | -3 |
   |---|---|---|---|---|
   | 打者 Meet（打率） | 0.39 | 0.32 | 0.21 | 0.08 |
   | 打者 Power（ISO） | 0.35 | 0.29 | 0.22 | 0.14 |
   | 投手 制球（-BB%） | 0.28 | 0.31 | 0.22 | 0.19 |
   | 投手 球威（K%） | 0.38 | 0.21 | 0.23 | 0.18（誤差大） |

   固定的 0.4/0.3/0.2/0.1 與自由估計的預測誤差幾乎一樣（Meet：2.667 vs 2.668），所以用 4-3-2-1 近似是合理的；各項的 95% CI 見 [`results/RESULTS.md`](results/RESULTS.md)。
3. **Series 1 與 Series 2 看的年份不同**（自由權重，lag 0 = 該卡所屬日曆年 Y）：
   - **S1 卡**：幾乎不看當年（Meet 0.01），用 **Y-1, Y-2, Y-3, Y-4**（0.45 / 0.28 / 0.17 / 0.09）。
   - **S2 卡**：把進行中的球季算進來，**Y（約 0.27）, Y-1, Y-2, Y-3**，Y-4 只剩 0.04。
   - 也就是兩者都是「最新的 4 季」，只是最新那季在 S2 是賽季中的部分成績。
4. **走力解釋力偏低**（R²≈0.5，Meet/Power 約 0.85），權重幾乎平坦且 CI 很寬，可能還有盜壘以外的因素（跑速、年齡等）；這個結論不要太當真。**スタミナ**的樣本只有 313 張（先發），CI 也寬。

![weights](results/weights.png)
![window length](results/window_length.png)

## OB／TS 球員

這兩類沒有「發售年」可對齊，所以每張卡自己從球員生涯挑最吻合的一季（或一個窗口），再用「標籤打亂」做對照（見 `analyze_career.py` 的說明）。

- **OB**：投手用單季（N=1）的誤差最小（球威 RMSE 1.91，N=4 為 2.19），**支持你說的「看單年度」**；打者的 N=1 到 N=4 幾乎分不出來（joint loss 0.58–0.62），**這份資料無法判斷**。
- **TS**：投手 N=1–2 最好（球威 RMSE 1.12，甚至比現役的擬合更緊）；打者則是 N=3–4 稍好（joint loss 0.44 vs N=1 的 0.50）。TS 打者可能不是純單季，但差距不大。
- 這段推論**力度明顯弱於現役**：卡片能選的賽季多，容易湊巧擬合；打亂標籤的對照只能部分校正。OB／TS 的「拿哪一季」本身不是資料裡的欄位，是推出來的。

詳細表格：[`results/RESULTS.md`](results/RESULTS.md) 第 4 節。

## 方法（簡述）

- **資料**：2024S1–2026S2 共 6 個 Series 的卡片（打者 1,445、投手 1,244，含 SP/覺醒/OB/TS 各類）。用 **Lv0（未特訓）** 數值，因為特訓加成是玩家操作。成績為 NPB 一軍公式戰 2020–2026，同名跨隊的合計。
- **特徵**：每季、每項能力選一個代表性指標（以前一年相關係數篩選）：Meet=打率、Power=ISO、走力=(盜塁+三塁打)/打席、球威=K%、制球=-BB%、スタミナ=IP/登板。各季先減掉當年聯盟平均，再往聯盟平均收縮（shrinkage 係數由 CV 決定），以處理出賽少的季。
- **模型**：`index = Σ w_k · r_k / Σ w_k`（缺的季自動重新歸一），`rating = a + b · index`。w 在單純形上用數值最佳化估計；也比較「各季乘以打席數」的版本（pooled）。
- **比較與不確定性**：以**球員為單位**分折的 5-fold CV RMSE 比較窗口 N=1..5；相鄰窗口用**球員 bootstrap 的配對差**檢定；權重 CI 也是球員 bootstrap（150–300 次）。另有固定方案（4-3-2-1、等權、幾何衰減）。
- **自我驗證**：`tests/test_weights.py` 用合成資料確認估計器能還原已知權重。

## 限制（請一起看）

- 只有 **S 級卡**，這是被篩選過的母體（偏強者），範圍受限會讓相關係數偏低，但不應改變權重排序。
- 「權重」是**有效權重**：遊戲真正的公式（可能含年齡、二軍成績、其他指標）不公開，這裡只能說「用這些公開指標時，哪種加權最貼近」。
- 外國球員名字的比對（如「R.マルティネス」）用姓比對，少數同姓者被略過；OB／TS 有 15 位名字找不到、27 位同名待確認（`data/raw/npb_career_matches.csv`，本機產生）。
- 沒有納入二軍成績與海外成績（大谷、山本等 WS 卡自然被排除）。
- S2 的「當年」是賽季中的部分成績，完整程度因發售日而異。

## 重現

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cd src
python -m prospi_weights.fetch_prospi        # ~45 分鐘（每次請求間隔 0.6 秒、有快取）
python -m prospi_weights.fetch_npb           # ~2 分鐘
python -m prospi_weights.build_dataset
python -m prospi_weights.fetch_npb_career    # OB/TS 生涯成績，~5 分鐘
python -m prospi_weights.analyze --kind both     # 窗口表與 bootstrap
python -m prospi_weights.analyze_extra           # 對齊窗口、命名方案、配對檢定
python -m prospi_weights.analyze_career --group OB
python -m prospi_weights.analyze_career --group TS
python -m prospi_weights.report              # 產生 results/RESULTS.md 與圖
cd .. && python -m unittest discover -s tests
```

## 資料

`data/raw/`、`data/processed/` 在 `.gitignore` 中：兩個來源的網站資料屬於各自的作者／機構，本 repo 不轉載整份資料表，只放程式與彙總後的結果（`results/`）。用上面的指令可在本機完整重現；爬蟲只做低頻率、有快取的請求。

## 授權

程式碼 MIT。結果檔（`results/`）為本專案的統計彙總，CC BY 4.0。
