# AGENTS.md — Inter-Agent 跨裝置交接與專案進度手冊

> **【給下一個 AI Agent 的強制讀取與更新規則】**
> 本檔案位於專案根目錄，供 **Antigravity** 在不同裝置上自動探索載入，作為跨對話、跨裝置的 **Inter-Agent 溝通與交接唯一事實來源（Single Source of Truth）**。
>
> **每位接手本專案的 AI Agent 必須遵守以下規則：**
> 1. **先讀後做**：在規劃或修改任何程式碼前，先完整閱讀本檔案第 1～4 節，確認目前專案進度、架構與路徑規範。
> 2. **遵守規範**：嚴格遵守第 3 節之路徑常數、執行環境與已知地雷規範。
> 3. **強制更新交接紀錄**：每次完成實質工作（修改程式碼、修 bug、訓練模型、更新資料集或設定）後，**必須於結束前同步更新本檔案**：
>    - 更新「第 2 節：專案進度與待辦事項」中的完成狀態與新發現的待辦項目。
>    - 在「第 4 節：變更與交接日誌」的**最上方（最新在最上）**依格式新增一筆紀錄（包含日期、基準 Commit、變更內容、異動檔案、驗證結果與給下一位 Agent 的交接備忘）。
>    - **誠實原則**：僅寫入本次對話中實際執行並觀測到的檔名、數據與指令驗證結果，不可憑記憶補寫未驗證的內容。

---

## 1. 專案概覽與模組架構

**Reels-Analyzer** 是一個針對**繁體中文健康／營養／醫學科普類 Instagram Reels（單人對鏡口播短影音）**打造的多模態數據蒐集、計量經濟去偏誤標籤、跨模態統計分析、深度學習建模與逐秒創作診斷系統。

- **資料集規模**：174 個 IG 帳號、3,000 支標準化短影音（`720×1280` 補黑邊對齊），經 OLS 粉絲規模殘差估值法去偏誤分級：
  - `good`（Top 25%）：750 支
  - `neutral`（Middle 50%）：1,500 支
  - `bad`（Bottom 25%）：750 支
- **全量時序特徵（33 維逐秒張量 `(T, 33)`）**：`8` 維宏觀視覺光影 + `20` 維臉部準共形 ROI 形變（5 區 × 4 統計量）+ `5` 維聲學與語意特徵。
- **Transformer 關鍵實驗進度**：
  - 三分類（33 維 `V8+Q20+A5` → 剪枝為 14 維 `V7+Q2+A5`，見 `crossModalTransformer/feature_pruning_33d/`）：Val Acc 由 `53.17%` 提升至 `53.83%`，Macro-F1 由 `0.4432` 提升至 `0.4710`。
  - 二分類（GOOD vs. BAD，14 維精簡模型，見 `crossModalTransformer/pruned_binary_14d/`）：Val Acc `72.67%`、ROC-AUC `0.7683`、F1 `0.7248`。

| 模組目錄 | 職責與核心技術 | 關鍵檔案 |
| :--- | :--- | :--- |
| `dataCurator/`、`dataCuratorService/` | Apify 爬蟲、MediaPipe 人臉出鏡率快篩（≥40%）、SenseVoice 轉錄、Netlify + Gemini 口播科普審核、`720×1280` 標準化 | `batch_scrape_and_curate.py`、`netlify/functions/evaluate_reels.js` |
| `accountsProcessing/` | 帳號四維度（ERV/VFR/SRV/CLR）評級與粉絲數爬取 | `classify_accounts.py`、`compute_account_metrics.py`、`scrape_account_followers.py` |
| `dataProcessing/` | OLS 粉絲規模去偏誤殘差估值、三級分類與資料目錄稽核工具 | `reels_classification.py`、`reels_classification_summary.json`、`check_*.py` |
| `videoProcessing/` | 宏觀光影色彩萃取、MediaPipe 468 點剛體對齊、準共形 Beltrami/Teichmüller 形變與熱圖分析 | `compute_color_lighting.py`、`compute_face_landmark.py`、`compute_qc_deformation.py`、`check_qc_with_repair.py` |
| `audioProcessing/` | PyAV/librosa 雙流音訊顯著性、時間戳估算與本地 `BAAI/bge-m3` 語意分析 | `compute_dual_stream_audio_saliency.py`、`compute_semantics.py`、`compute_transcript_with_timestamps.py` |
| `crossModalAnalysis/` | 解剖功能區 ROI Pooling（`(T, 33)` `.npz`）、Mask-Aware 視聽同步計算與三因子 HC3 迴歸 | `build_multimodal_dataset.py`、`compute_cross_modal_saliency.py`、`analyze_cross_modal_tri_factor.py` |
| `crossModalTransformer/` | 33 維／14 維資料集建置、特徵剪枝與稽核、Transformer 訓練、逐秒診斷與 DP 動態規劃 B-Roll 排程 | `prepare_transformer_dataset_all_features.py`、`feature_pruning.py`、`train_transformer_lite_binary.py`、`diagnose_reel_video.py` |

---

## 2. 專案進度與待辦事項

### 已完成里程碑
- [x] **自動化爬蟲與資料集建置**：完成 174 帳號、3,000 支科普口播短影音清洗與標準化。
- [x] **帳號與影片去偏誤分級**：完成 `accountsProcessing/` 評級與 `reels_classification.py` OLS 殘差分級輸出。
- [x] **多模態特徵萃取與對齊**：完成視覺光影、準共形形變（QC）、音訊顯著性、BGE-M3 語意與 33 維時序對齊。
- [x] **Transformer 訓練與特徵剪枝**：完成 33 維三分類、特徵歸因與剪枝實驗（`feature_pruning_33d/`），以及 14 維二分類（GOOD vs. BAD）訓練與消融稽核（`pruned_binary_14d/`）。
- [x] **全專案路徑標準化與拼字修復（Commit `f3c7f55`）**：修復 `transformer_engine_all_featuers` 拼字，統一全專案 35 支 Python 腳本改用 `config.py` 常數，並將所有 `D:\reels` 替換為 `D:\NewReels`。
- [x] **建立跨裝置 Inter-Agent 交接文件**：建立根目錄 `AGENTS.md`。

### 進行中／待辦與潛在後續任務
- [ ] **將 14 維二分類模型整合進診斷工具（視後續需求決定）**：目前 `crossModalTransformer/diagnose_reel_video.py` 仍載入 33 維三分類模型（`transformer_engine_all_features/`），尚未整合最新的 14 維剪枝二分類模型（`pruned_binary_14d/`）。
- [ ] **微幅清理項目**：`crossModalTransformer/train_transformer_all_features.py` 第 1 行 `#!/usr/bin/env python3` 前方有 4 個多餘空白（原有未異動狀態）；`crossModalTransformer/diagnostic_outputs/` 目前為未追蹤（untracked）的測試輸出目錄，視需要決定是否納入 `.gitignore` 或清理。
- [ ] **依最新 `prepare_transformer_dataset_all_features.py` 重建張量（如在新環境重跑時）**：已將輸出路徑修正為 `transformer_engine_all_features/`，若要在無既有 `.pt` 檔的新裝置重跑管線，直接執行即可對齊下游腳本。

---

## 3. 開發規範、執行環境與跨裝置注意事項

### Python 執行環境
- 本專案使用 **Python 3.12**（`pyproject.toml` 與 `uv.lock` 管理相依套件）。
- 在 Windows 環境下請使用 `py`（Python Launcher）或 `uv run python`；注意 WindowsApps 內的 `python` stub 可能無法正常執行。

### 路徑規範：`config.py` 為唯一事實來源
所有腳本必須透過 `config.py` 引用路徑，**禁止在其他 `.py` 檔案中硬編碼 `D:\...` 或手動拼接共用資料路徑**：
- **專案內部目錄常數**：`ROOT_DIR`、`ACCOUNT_DATA_DIR`、`REELS_DATA_DIR`、`ACCOUNT_PROC_DIR`、`VIDEO_PROC_DIR`、`AUDIO_PROC_DIR`、`DATA_PROC_DIR`、`CROSS_MODAL_PROC_DIR`、`TRANSFORMER_DIR`、`DATA_CURATOR_DIR`
- **外部磁碟目錄常數**：
  - `DEFAULT_REELS_DIR = Path(r"D:\NewReels")`
  - `NEW_REELS_DIR = Path(r"D:\NewReels")`
  - `NEW_REELS_DATA_DIR = Path(r"D:\reelsData")`
  - `HF_MODELS_DIR = Path(r"D:\hf_models")`
- **共用檔案常數**：`DEFAULT_REELS_CLASS_JSON`、`MODEL_FILE_NAME`、`CANONICAL_TRIANGLES_FILE`
- **跨裝置切換提示**：若在其他電腦的媒體磁碟代號或路徑不同，**僅需修改 `config.py` 的外部路徑常數**即可套用至全專案。

### 必避地雷（Pitfalls）
1. **區分 `D:\reels` 與 `D:\reelsData`**：舊影片路徑 `D:\reels` 已全面淘汰並指向 `D:\NewReels`（`NEW_REELS_DIR` / `DEFAULT_REELS_DIR`）；而 `D:\reelsData` 為外部原始爬取 JSON 目錄（對應 `NEW_REELS_DATA_DIR`），切勿混用或誤改。
2. **`sys.path` 引導順序**：任何位於子目錄且可能單獨執行的腳本，必須在 `from config import ...` **之前**將專案根目錄加入 `sys.path`（`PROJECT_ROOT = Path(__file__).resolve().parent.parent`）。
3. **跨模組匯出變數相依**：`videoProcessing/compute_face_landmark.py` 必須保留 `MODEL_FILE_NAME` 與 `DEFAULT_VIDEO_CLASS_JSON`（`str` 型別），因 `videoProcessing/check_qc_with_repair.py` 會直接從該檔匯入。
4. **Python 字串內的 `\N` 跳脫問題**：在非 raw string 的 docstring 或註解字串中寫 `D:\NewReels` 會觸發 `SyntaxError: malformed \N character escape`，請務必寫為 `D:\\NewReels` 或使用 raw string `r"""..."""`。

---

## 4. 變更與交接日誌（最新在最上）

### 範本（供下一個 Agent 複製使用）
```markdown
### YYYY-MM-DD — <任務簡述>
- **基準 Commit**：`<git short hash>`
- **完成項目**：
  - ...
- **主要異動檔案**：
  - `path/to/file.py`：...
- **驗證結果**：
  - ...（僅填寫實際執行與觀測到的命令與輸出）
- **給下一位 Agent 的交接備忘**：
  - ...
```

---

### 2026-12-03 — 建立跨裝置 Inter-Agent 交接文件（AGENTS.md）
- **基準 Commit**：`f3c7f55`
- **完成項目**：
  - 於根目錄建立 `AGENTS.md`，整理專案架構、實驗與訓練現況、跨裝置路徑規範、已知地雷及標準化 Inter-Agent 交接更新機制。
- **主要異動檔案**：
  - `AGENTS.md`（新增）
- **驗證結果**：
  - 確認檔案建立於專案根目錄並核對 `git status -s` 與專案內現有檔名／指標一致。
- **給下一位 Agent 的交接備忘**：
  - 本機最後一個程式碼 commit 為 `f3c7f55`；完成本檔後若使用者在同裝置提交並切換至其他裝置，請先確認 `config.py` 中 `D:\NewReels`、`D:\reelsData`、`D:\hf_models` 在目標機器的實際位置。

### 2026-12-03 — 修復資料集目錄拼字、全面統一 `config.py` 路徑並淘汰 `D:\reels`
- **基準 Commit**：`ca4c7f0` → 已提交為 `f3c7f55`
- **完成項目**：
  - 修正 `crossModalTransformer/prepare_transformer_dataset_all_features.py` 的 `OUTPUT_DIR` 拼字（`transformer_engine_all_featuers` → `transformer_engine_all_features`）。
  - 更新 `config.py`：`DEFAULT_REELS_DIR` 改為 `Path(r"D:\NewReels")`，並新增 `DATA_CURATOR_DIR` 與 `HF_MODELS_DIR`。
  - 將全專案各模組（`accountsProcessing`、`audioProcessing`、`crossModalAnalysis`、`crossModalTransformer`、`dataCurator`、`dataProcessing`、`videoProcessing`）共 35 支 `.py` 檔案全面對齊 `config.py` 常數，消除所有 `D:\reels` 硬編碼。
  - 順手修復 `dataCurator/curate_reels_with_trascript.py` 的 `sys.path` 順序錯誤，以及 `audioProcessing/compute_dual_stream_audio_saliency.py` 第 613 行 docstring 中的 `\N` 語法錯誤。
- **主要異動檔案**：
  - `config.py` 及跨 7 個模組目錄共 35 支 Python 檔案（詳見 commit `f3c7f55` diff；另有既有工作區異動帶入 `diagnose_reel_video.py` 與 `train_transformer_all_features.py`）。
- **驗證結果**：
  - 正則掃描全庫 `.py` 檔：`featuers` 殘留 0 筆、`D:\reels`（排除 `D:\reelsData`）殘留 0 筆、`config.py` 外硬編碼 `D:\` 路徑 0 筆。
  - `py -c "import config; ..."` 成功印出 `D:\NewReels D:\NewReels D:\reelsData C:\Users\Anthony\Documents\GitHub\Reels-Analyzer\dataCurator D:\hf_models`。
  - 全專案 60 個 `.py` 檔案皆通過 `py -m py_compile` 編譯驗證（exit code 0）。
- **給下一位 Agent 的交接備忘**：
  - 若後續修改 `diagnose_reel_video.py` 或訓練腳本，請留意該檔於 `f3c7f55` 前已改寫為 33 維診斷與 DP B-Roll 排程版本，未來若要接上 `pruned_binary_14d/` 需同步調整輸入維度與權重載入邏輯。
