# 地端看懂圖片（視覺語言模型）

在這台 Mac（M2 Pro、32 GB）用 Ollama 的視覺模型看圖：描述圖片、把收據整理成 JSON，並用一組答案已知的合成收據量欄位正確率。全部在本機跑，圖片不會送到外部。

> 來源：`local-translate` 專案的 `其他地端練習範例.md` ③。練到：多模態輸入（圖片＋文字）、結構化輸出（JSON schema）、評估（欄位正確率、驗證組）。

## 進度

| 項目 | 狀態 |
|---|---|
| 描述圖片 `lv-describe` | ✅ 2026-12-21 |
| 收據 → JSON `lv-extract`（JSON schema＋pydantic 檢查、失敗重試一次） | ✅ 2026-12-21 |
| 合成收據樣本＋評估 | ✅ 2026-12-21：調整用 12 張、驗證組 20 張都全對 |
| 用真實照片測 | 還沒做（自己的照片放 `images/`，不進 git） |

### 下次從這裡繼續

（2026-12-21：第一版完成，練習暫停。）可以接著做：
- 拿自己拍的收據、截圖測（放 `images/`），合成樣本太乾淨，真實照片一定會掉分。
- 比較模型：`qwen3-vl:2b-instruct`（小、快）、`qwen3-vl:8b`（思考版）、`gemma3`；比較 `max_side`（圖縮多小還看得懂）。
- 換題目：截圖 → 表格、名片 → 聯絡人，做法一樣（改 schema、改提示詞、做一組有答案的樣本）。

## 怎麼執行

```bash
# 1. Ollama 要在跑，並下載視覺模型（約 6 GB）
ollama pull qwen3-vl:8b-instruct

# 2. 描述圖片（或用 --prompt 問問題）
uv run lv-describe samples/receipt_02.png
uv run lv-describe 照片.jpg --prompt "這張圖裡有幾個人？"

# 3. 收據 → JSON（可一次給多張）
uv run lv-extract samples/receipt_01.png

# 4. 評估
uv run python scripts/make_samples.py                                   # 產生 samples/（12 張，seed 1）
uv run python scripts/make_samples.py --n 20 --seed 2 --out samples_holdout   # 驗證組（不進 git）
uv run python scripts/evaluate.py [--samples samples_holdout] [--model ...] [--max-side 960] [--tag 說明]
```

設定在 `config.yaml`（模型、溫度、圖片長邊上限）。評估紀錄寫在 `runs/`（不進 git）。

## 程式結構

```
src/lv/
  ollama.py    呼叫 Ollama：圖片轉正、縮小、轉 base64，跟文字放在同一則訊息；可帶 JSON schema（format）
  receipt.py   收據的 schema（pydantic）、提示詞、抽取＋驗證失敗重試；日期換算與品名清理在這裡用程式做
  cli.py       lv-describe、lv-extract
scripts/
  make_samples.py  產生合成收據圖＋答案（虛構店名與品項，圖上印「測試樣本」）
  evaluate.py      逐欄比對答案，算正確率
samples/       調提示詞用的 12 張合成收據＋答案
```

## 結果（2026-12-21，qwen3-vl:8b-instruct，max_side 1280）

| 版本 | 改了什麼 | 全對 | 品名 | 數量 | 日期 | 每張 |
|---|---|---|---|---|---|---|
| v1 | 第一版提示詞 | 2/12 | 65% | 88% | 92% | 13.4s |
| v2 | 寫清楚「x2 是數量」、日期改成照抄、民國年由程式換算 | 9/12 | 90% | 94% | 100% | 6.4s |
| v3 | 加一條「3 顆、12 入是包裝規格」 | 5/12 | 73% | 100% | 100% | 6.4s |
| **v4** | 品名結尾的「x2」改由程式清掉 | **12/12** | 100% | 100% | 100% | **6.0s** |
| v4 驗證組 | 沒看過的 20 張（seed 2） | **20/20** | 100% | 100% | 100% | 4～5s（Chrome 同時用 GPU 時約 14s） |

店名、總金額、品項數、每列金額從 v1 起就是 100%。

## 學到的事

- **模型算術不可靠，換算交給程式**：請模型把民國 115 年換成西元，它算成 2024。改成「照收據原樣抄」，再由 `parse_date` 加 1911，日期就全對了。
- **提示詞很敏感，固定規則交給程式**：v3 多寫一條「包裝規格留在品名」，數量全對了，模型卻又把「x2」塞回品名（全對從 9 張掉到 5 張）。品名結尾的「x2」是固定格式，用正規表示式清掉（`Item.strip_quantity`）最穩。
- **結構化輸出**：Ollama 的 `format` 給 JSON schema，模型只會輸出符合格式的 JSON（不會多講話）；內容對不對仍要用 pydantic 檢查，失敗就把錯誤訊息告訴模型重試一次。
- **輸出越短越快**：v1 品名多帶「x2」、偶爾要重試，每張 13 秒；v2 之後約 6 秒。
- **思考版關不掉思考**：預設的 `qwen3-vl:8b` 是思考版，`think: false` 沒效，會先用簡體中文想一大段，描述一張圖用了 50 秒、1024 個 token 全花在思考，答案是空的。改用 `qwen3-vl:8b-instruct`。
- **要拿沒看過的資料驗證**：提示詞是對著 12 張調的，換一批 20 張（不同亂數種子）也全對，才比較能相信不是剛好適合那 12 張。
- **測試資料本身也會出錯**：第一版樣本用的宋體字型（`Songti.ttc` 第一套是簡體 Songti SC Black）缺「測、據、鮮」等繁體字，印出來是空白，模型照實念出「便 x2」「可」。換成 TC 那套才正確；檢查字型缺字可以用 fontTools 的 cmap。
- **GPU 被搶就變慢**：同一批圖平常每張 4～6 秒，Chrome 同時在用 GPU 時變成約 14 秒。量速度時要關掉其他吃 GPU 的程式。

## 注意

- 合成樣本很乾淨（印刷字、輕微傾斜模糊），真實的熱感紙收據、手機照片會難很多，上面的正確率不代表真實情況。
- 自己的圖片（可能有個資）放 `images/`，已排除在 git 之外。
