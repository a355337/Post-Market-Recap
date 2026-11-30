# 專案精進 Checkpoint

日期：2026-11-30
狀態：P0 本機驗證通過；P1 Python 最低版本已調整，核心模組拆分進行中。

## 本次完成

- 檢視專案模組、測試、GitHub Actions workflow、依賴清單與 README。
- 新增 [PLAN.md](PLAN.md)，記錄分階段目標、優先級、完成條件與建議順序。
- 確認現有測試涵蓋來源蒐集、排程、腳本與引用、快取、音訊合成、RSS 發佈及相關工具。
- 在 `.github/workflows/podcast.yml` 加入獨立單元測試工作；生成／發佈工作需等待測試成功。
- 根據目前允許的最低依賴版本 metadata，確認 `google-adk 2.15.0` 與 `google-genai 2.34.0` 均要求 Python 3.11 以上，README 最低版本已由 3.10 調整為 3.11。
- 設定 Python 3.11／3.12 單元測試矩陣；生成／發佈仍只使用 Python 3.12，避免重複生成。
- 將市場行事曆與排程邏輯抽至 `market_calendar.py`；`podcast.py` 繼續匯入並公開原有函式與 `TAIPEI`，維持舊呼叫方式。
- 將每日節目快取路徑、原子寫入、驗證與讀取抽至 `episode_cache.py`；保留 `podcast.py` 中 `_episode_cache_path`、`_write_episode_cache`、`_load_episode_cache` 相容別名。
- 新增快取模組往返及無效格式測試，涵蓋台股快取檔名與來源資料還原。

## 驗證

- 執行命令：`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
- 執行環境：Python 3.14
- 結果：70 項測試通過。
- 測試輸出另有一則 `ResourceWarning`（清理 HTTP 401 `HTTPError`）；測試仍通過，尚未列為本計畫必要修改。
- `git diff --check` 通過。
- 在隔離的 Python 3.12 環境安裝 `requirements.txt` 後，67 項測試通過。
- Python 3.11 尚未在本機執行；CI 矩陣仍待 GitHub Actions 實際驗證。

## 已確認的待辦

1. **P1：** 繼續漸進拆分 `podcast.py`，每次維持相容性並驗證既有測試。
2. **P1：** 在 GitHub Actions 驗證 Python 3.11／3.12 測試矩陣。
3. **P2：** 依營運需要改善失敗診斷、產物保留與重試指引。

## 尚未執行／限制

- 本次變更包含 workflow、README、規劃文件及市場行事曆模組拆分；未修改相依套件。
- 新增的 Python 3.11／3.12 CI 矩陣尚未在 GitHub Actions 實際驗證。
- 尚未執行 GitHub Actions、外部 API 整合測試或實際 Podcast 生成。

## 下一個 checkpoint

選擇下一個低耦合責任從 `podcast.py` 抽離；已完成快取模組拆分，下一步可考慮音訊合成／轉檔或文字生成邊界。
