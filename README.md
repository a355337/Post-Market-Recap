# 台美股每日收盤 Podcast

每天台灣時間早上 05:00 與下午 14:30，各產生一集約 30 分鐘的繁體中文單一主持人 Podcast。早上是台股開盤前四小時，聚焦最近一個美股交易日；下午是台股收盤後一小時，聚焦台股收盤。若對應市場休市，則整理近期台美新聞並展望該市場下一個開盤日。節目以 RSS／官方資料為來源，由 Google Agent Development Kit（ADK）中的 Gemini Agent 撰稿與合成 MP3；每集另存逐字稿與來源清單。

## 安裝

需要 Python 3.11 以上。Gemini API 會產生費用；請先在 Google AI Studio 建立 API key。

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

編輯 `.env`，將 `GEMINI_API_KEY` 設為自己的 API key。不要提交 `.env`。

## 單獨測試 Twelve Data API key

在 `.env` 設定 `TWELVE_DATA_API_KEY` 後，執行一次 SPY 報價請求：

```powershell
.\.venv\Scripts\python.exe twelve_data_check.py
```

可用 `--symbol QQQ` 或 `--symbol DIA` 改測其他 ETF。程式不會輸出 API key。

## 測試 Gemini 文字與搜尋

```powershell
.\.venv\Scripts\python.exe gemini_check.py
```

此工具先測一次一般文字生成，等待 2 秒後再測 Google Search grounding，分別顯示兩項結果。Grounding 測試會呼叫搜尋工具，可能產生用量費用。

## 探測可用的 Grounding 模型

```powershell
.\.venv\Scripts\python.exe gemini_grounding_probe.py
```

依序測試幾個 Gemini 3+ 模型並檢查 grounding 引用。遇到 429 配額錯誤會預設停止，避免重複送出搜尋請求；若仍要繼續測其他模型，可加 `--continue-on-quota`，但可能產生額外費用。

## Spotify for Creators 上傳（暫停）

目前暫時不上傳 EP2，也不將獨立上傳工具整合至 `podcast.py`。請勿執行 `spotify_uploader.py`；待登入與驗證流程確認可用後，再恢復上傳測試。工具仍保留，密碼使用 Windows keyring，預設使用 Chrome。

若日後恢復上傳，GitHub Actions 還需另行處理認證與人工驗證：Windows keyring 不會隨工作移至 Ubuntu runner，且目前流程需要在瀏覽器完成驗證、選擇節目並檢查草稿，尚不能直接用於無人值守工作流程。

## 立即測試

```powershell
.\.venv\Scripts\python.exe podcast.py --once --force
```

`--force` 會略過週末／國定假日檢查；一般手動執行 `--once` 則遵守上班日限制。

## ADK Web 介面

在專案根目錄啟動 ADK Web：

```powershell
.\.venv\Scripts\adk.exe web
```

在 Web UI 選擇 `market_podcast_agent`。只有在明確要求生成時，Agent 才會執行每日節目或主題報告工具；工具會呼叫資料來源與 Gemini API，並在 `output/` 寫入音訊及逐字稿，可能產生 API 費用。每日自動節目分為早上美股時段與下午台股時段，主題報告預設 30 分鐘，可指定 1 至 120 分鐘。

## 主題報告

使用 `--subject` 產生單一主題的繁體中文報告與 MP3，不受工作日限制：

```powershell
.\.venv\Scripts\python.exe podcast.py --subject 黃仁勳
.\.venv\Scripts\python.exe podcast.py --subject 黃仁勳 --minute 10
```

每次執行會用指定主題動態查詢 Google News RSS，並合併現有 RSS、SEC 與行情資料；文字模型依語意判斷相關來源，不依賴特定人物、公司或主題的程式碼別名。報告只根據提供且相關的來源撰寫；若沒有可引用的資料就會停止，不會憑空生成。`--minute` 可指定主題報告的目標音訊長度（預設 30 分鐘，允許 1 至 120 分鐘）。報告會分段撰寫，依每分鐘至少 300 個非空白中文字估算目標篇幅；這個估算依既有 MP3 的實測速度調整。若來源不足或生成內容未達目標下限，程式會明確報錯，不會合成明顯過短的音訊。實際秒數仍會受文字密度與 TTS 音訊長度影響。每次 MP3 完成後，程式會量測輸出 MP3 長度，並將指定/實際分鐘數、送入 TTS 的非空白字數、實測字/分鐘，以及依「本次字數 × 指定分鐘 ÷ 實際分鐘」推算的下次目標字數，存成 `_時長分析.txt`。報告會附引用與來源清單，並使用 Gemini TTS 及固定主持人 Voice ID；主題報告檔名為 `<主題><年月日>.mp3`，例如 `黃仁勳20261127.mp3`，逐字稿使用相同檔名主體並存為 `.txt`，送交 TTS 前已清除來源標註的文字另存為 `_TTS逐字稿.txt`，來源另存 `_sources.txt`。

## GitHub Actions 自動生成與 GitHub Pages 發布

GitHub Actions 每天在台灣時間 05:00（台股開盤前四小時，聚焦美股）及 14:30（台股收盤後一小時，聚焦台股）自動生成節目，包含週末與休市日；休市時改為整理近期台美新聞並展望下一個相應市場開盤日。GitHub Actions 的排程時間以 UTC 設定，實際啟動可能因 GitHub 排程負載而延後。也可在 GitHub 專案 **Actions → Generate and publish podcast → Run workflow** 輸入主題，手動生成主題報告。手動報告可設定 1 至 120 分鐘，預設 30 分鐘。

首次使用前，請在 GitHub 專案 **Settings → Secrets and variables → Actions** 設定：

- `GEMINI_API_KEY`（必要）：Google Gemini API key。
- `PODCAST_EMAIL`（必要）：RSS 擁有者聯絡信箱，會公開顯示在 RSS feed。
- `TWELVE_DATA_API_KEY`（選用）：行情資料 API key。
- `SEC_USER_AGENT`（選用）：SEC EDGAR 聯絡資訊，例如 `TaiwanMarketPodcast/1.0 (you@example.com)`。

每次生成流程也會將 `output/podcast.log` 與完整的 `_TTS逐字稿.txt` 上傳至該次 GitHub Actions 執行的 **Artifacts**，保留 30 天；即使生成或發布失敗也會嘗試上傳。可在 workflow 執行記錄頁面下載 `podcast-debug-...` artifact 進行除錯。

先手動執行一次 workflow，讓它建立 `gh-pages` 分支；再到 **Settings → Pages** 將發布來源設為 `Deploy from a branch`、分支 `gh-pages`、目錄 `/(root)`。之後每次工作流程會把 MP3、RSS 與播放清單更新到 GitHub Pages，並保留舊集數。GitHub Pages 發布容量上限為 1 GB，請留意累積音檔大小。預設封面為程式產生的圖表設計；可在 `gh-pages` 分支根目錄放置自訂 `cover.png`（1400×1400 至 3000×3000），取代預設封面。

RSS feed 位址為 `https://<GitHub 帳號>.github.io/<repository>/feed.xml`，可在 Spotify for Creators 的 RSS 設定中提交。GitHub Actions 排程由 GitHub 管理；需在預設分支保留此 workflow，且 GitHub Actions 有足夠用量。

## 本機每日排程（備用）

若不使用 GitHub Actions，也可讓程式在登入 Windows 時啟動，並由 Python 依 `Asia/Taipei` 時區每天等待 05:00（美股）與 14:30（台股）：

```powershell
.\install_task.ps1
```

此排程會在目前 Windows 使用者登入時啟動；排程器執行期間需保持該使用者登入。兩個時段都會生成節目，市場休市時會整理台美近期新聞並展望下一個開盤日。若要移除：

```powershell
Unregister-ScheduledTask -TaskName TaiwanMarketPodcast -Confirm:$false
```

也可以在終端機直接啟動常駐排程：

```powershell
.\.venv\Scripts\python.exe podcast.py --schedule
```

## 輸出與設定

預設輸出在 `output/`：MP3、逐字稿、Spotify 說明、來源清單及執行記錄。每日 MP3 標題由本集重點摘要加台灣日期組成，格式為 `<重點><年月日>.mp3`；主題報告則為 `<主題><年月日>.mp3`，標題不含「台股收盤」、「美股盤後」、「主題報告」或 EP 編號。另產生 Spotify 摘要 sidecar，可直接複製到 Spotify。程式從 CNBC、聯準會與 BLS RSS 收集資料，並分別搜尋台股與美股近期新聞，再交給 Google ADK 的 Gemini Agent 撰稿與合成語音；不使用 Google Search grounding。SEC 8-K feed 與 Twelve Data 行情可選擇設定；行情以 SPY、QQQ、DIA ETF 作為指數代理，並非指數本身的點位。未設定行情 API 時，節目不會猜測點位或漲跌幅。

撰稿時會把輸出資料夾中最近三集逐字稿（每集最多 2,500 字元）附在提示中，協助延續敘事並避免重複。前集內容僅作脈絡參考，不能作為新聞事實或行情數字的依據；所有事實仍須由本段最新來源支持。

每日稿會檢查各單元是否重複前文；偵測到重複時會要求 Gemini 重寫一次，若仍重複就停止生成，避免把已知重複內容合成並發布。逐字稿會在開始 TTS 前寫入 `.txt` 並保留；實際送交 TTS 前會將主持人標籤、單一或多個來源標註（例如 `[S13, S15]`）及裸露的來源 ID 清理乾淨，並另存為 `_TTS逐字稿.txt`。摘要、來源與逐字稿也會暫存為當日快取；若 TTS 失敗，重新執行會沿用快取，不必重新收集來源或生成逐字稿。整集成功後會刪除快取檔，但不會刪除逐字稿。

預設文字模型為 `gemini-3.5-flash-lite`，由 Google ADK Agent/Runner 呼叫；TTS 使用 `gemini-3.8-flash-tts` 及固定單人 Voice ID `voice_x3oo1ycwy9ne`，套用沉穩、理性的財經主播播報風格。依目前 TTS 配額（3 RPM、10K TPM），逐字稿會在句子／段落邊界穩定切成每段最多 3,000 字元，必要時才在長句內切分；每個請求至少間隔 21 秒，依序合成後再依原順序合併音訊。每日兩集各不超過約 12,000 字元時，預計最多使用 8 次 TTS 請求，為 10 RPD 保留重試與其他工作的空間。SEC EDGAR User-Agent 固定於 `podcast.py`，並使用 `a355337@gmail.com` 作為聯絡 Email。若要行情代理報價，設定 [Twelve Data API key](https://twelvedata.com/)，每集會查詢 SPY、QQQ、DIA 三個 ETF。RSS 失敗會記錄警告；所有來源都無法取得時，程式會停止而不讓 Gemini 補猜資料。腳本會記錄實際音訊長度；播讀速度與模型生成內容會使每集長度略有差異。

Google ADK 文字請求遇到 HTTP 429（速率限制）或 503（服務暫時無法使用）時，最多嘗試 5 次（含首次請求），初始退避 1 秒。TTS 的 429／503 重試同樣最多 5 次，但初始退避為 21 秒，配合每分鐘 3 次的配額；兩者都採指數退避並加隨機抖動，退避上限為 60 秒。其他錯誤直接回報。若重試仍失敗，手動 `--once` 會報錯結束；常駐排程會記錄錯誤，並於下一個台灣時間 05:00 或 14:30 時段再試。

單元稿與主題報告都會驗證來源標記；若標記缺漏或引用不存在的來源 ID，程式最多要求修訂 3 次。每日單元稿若仍未通過，會再針對該段做 1 次最後重試，明確提供可用來源 ID；仍無有效標記就報錯並停止發布。主題報告修訂 3 次後仍無有效標記時也會明確報錯。常見全形括號標記（例如 `［S01］`、`【S01】`）會正規化為標準格式 `[S01]`，並照常驗證來源 ID。

ADK Agent 請求會在 `output/podcast.log` 記錄開始、完成耗時及失敗／中斷時的例外堆疊，不會記錄提示詞或 API key。

內容僅供資訊參考，不構成投資建議。

## 測試

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

GitHub Actions 每日排程會略過兩版本 Python 測試矩陣，只執行生成與發布；手動 workflow dispatch 仍先跑完整測試矩陣。這可避免每月約 60 次排程重複啟動 120 個測試工作，並以 pip cache 減少測試與生成工作安裝依賴所需時間。TTS 方面，若每天兩集各切成 4 段，21 秒間隔最多增加約 63 秒／集，約 63 runner 分鐘／30 天；實際等待時間會扣除每次 API 請求本身的耗時。GitHub 免費執行分鐘數依帳號方案與 repository 可見度而異，請以 **Settings → Billing** 的實際用量為準。
