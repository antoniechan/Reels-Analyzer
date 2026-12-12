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
- [x] **升級 `crossModalTransformer/diagnose_reel_video.py` 多維度診斷與互動式視窗**：支援同一區段列出所有需修改特徵、全繁中可讀指標名稱（不顯示特徵代號）、綜合評分過低時觸發 B-Roll 切鏡指引，以及計算後自動開啟左影片播放／右同步特徵軌跡與時間指針的桌面互動視窗（含 `--no-gui` 選項）。
- [x] **診斷並升級語意特徵引擎 v2（`audioProcessing/compute_semantics.py`）**：修復單片 Min-Max 抹平訊號、BGE-M3 CLS Pooling 錯配、無標點短句崩塌與單一健康領域向量擠壓問題，納入繁中＋廣東話語篇／修辭／節奏／前 5 秒鉤子特徵並產出全庫 3,000 支影片統計與 5-Fold CV 基準稽核報告（`analyze_semantic_features.py`）。
- [x] **以完整 FP32 CLS-pooled BGE-M3 + 廣東話詞典重算並替換全庫 3,000 份 `*_audio_saliency.json`**：透過本機 `D:\hf_models\bge-m3` 完成 66,626 句不重複短句的 FP32 CLS 編碼與快取（`bge_m3_clause_embeddings_cache.npz`），原位更新 3,000 份 `*_semantic.json` 與 `*_audio_saliency.json`（保留既有 ResNet-18 `acoustic_score` 與 `saliency_grad_mean`，寫入去偏 `abs_semantic_density` 與 v2 逐秒／彙總欄位），同步更新 `dual_stream_audio_saliency_all_records.json` 與 `compute_dual_stream_audio_saliency.py`。
- [x] **確立主要開發基地預設 Python 環境與全庫腳本完整性修復**：建立 `.python-version`（`3.12`），修復 25 支子目錄腳本缺失 `PROJECT_ROOT` `sys.path` 引導、`train_transformer_all_features.py` shebang 縮排及 `feature_pruning.py` 重複 LayerNorm／輸出欄位筆誤（全庫 64 支 `.py` 編譯與 AST 稽核全數 0 錯誤）。
- [x] **Semantic v2 非破壞性資料集建置、3 分類／二分類對照與增強版混合 Transformer 訓練**：建立 `crossModalTransformer/semantic_v2_experiments/`（`prepare_transformer_dataset_semantic_v2.py`、`benchmark_semantic_v2.py`、`train_enhanced_transformer_v2.py`），在不改動原有 `D:\NewReels` 視音訊庫與既有模型下，完成 80/20 Holdout、5-Fold Video-CV 與 5-Fold Account-Group CV 全面對照。
- [x] **全庫時間升冪重新編號遷移與每月增量爬蟲升級**：以 `dataProcessing/reindex_videos_ascending.py` 將 174 帳號、3,000 支影片全面改為時間升冪（`video_001` 最舊 → `video_N` 最新，同步所有媒體檔、表頭、JSON、8 份有效 CSV 與 3 份 `.pt`）；並升級 `dataCurator/` 為支援 `--month YYYY-MM`、`onlyPostsNewerThan`、`skipPinnedPosts`、`scrape_state.json` 去重記憶與升冪追加之每月增量採集引擎。
- [x] **Semantic v2 三模態計量迴歸、Exact Shapley $R^2$ 與非線性排列貢獻度分析**：以 `crossModalAnalysis/analyze_tri_modal_semantic_v2.py` 重算 Semantic v2 Mask-Aware 視聽同步並整合四大模態共 40 個無共線性指標（最高 Centered VIF = `7.58`），完成 6 大應變數之 HC3 OLS、Pratt %／半偏 $\Delta R^2$、創作者內固定效應（FE）、Exact Shapley $R^2$ 拆解與 5-Fold OOF `HistGradientBoosting` 排列重要度分析，成果存於 `crossModalAnalysis/tri_factor_results_semantic_v2/`。
- [x] **新增 Concat AI 剪輯指引 JSON 匯出與轉換引擎（`crossModalTransformer/concat_edit_guide.py`）**：將 `diagnose_reel_video.py` 的 Transformer 分級、GOOD-tier Z-score 診斷與 DP B-Roll 切鏡排程轉譯為對齊本地 `concat` 剪輯軟體 MCP 工具與套件參數上限的 `*_concat_guide.json`（`schema_version: "reels-concat-guide/1.0"`），支援全片視音訊問題自動升格去重、安全參數映射、時序行動與 A-Roll 保留亮點，並整合至 `diagnose_reel_video.py` 預設輸出流程。
- [x] **建置 Google Colab 版影片診斷與互動式時間軸 GUI（`crossModalTransformer/diagnose_reels_colab.ipynb` & `colab_viewer.py`）**：產生輕量 GOOD-tier 基準快取 `good_tier_baseline.json`（750 支 GOOD 影片、47,625 幀），將 `diagnose_reel_video.py` 核心推論拆為可重複呼叫之 `diagnose_video()` API（`concat_edit_guide` 設為可選相依）並加入 Linux Noto CJK 字型設定；同時於 `colab_viewer.py` 建置無 Concat 相依的 6 分頁零 CDN HTML5 + Canvas 雙欄 GUI（含滑鼠懸停數值提示、點擊拖曳時間軸、每張圖表即時秒級讀數，以及「全 33 項特徵數值」單項放大時間線＋逐秒數值表），並支援匯出 `*_feature_timeline.csv` 與 `.zip` 完整報告。

### 進行中／待辦與潛在後續任務
- [ ] **將 Semantic v2 增強版 Transformer（或 14 維二分類模型）整合進診斷工具（視後續需求決定）**：目前 `crossModalTransformer/diagnose_reel_video.py` 仍載入舊版 33 維三分類模型（`transformer_engine_all_features/`），後續可視需求改接 `semantic_v2_experiments/best_enhanced_3class.pth` / `best_enhanced_binary.pth` 或 `pruned_binary_14d/`。
- [ ] **將更新後的 `*_audio_saliency.json` 重新打包進 `*_multimodal_seq.npz`（視上游分析需求決定）**：Transformer 實驗已透過 `prepare_transformer_dataset_semantic_v2.py` 非破壞性對接 Semantic v2；若 `crossModalAnalysis/` 迴歸管線需同步採用新版 `*_audio_saliency.json`，屆時可執行 `crossModalAnalysis/build_multimodal_dataset.py`。
- [ ] **微幅清理項目**：`crossModalTransformer/diagnostic_outputs/` 已於 `40f7c0e` 提交追蹤，視需要決定是否改納入 `.gitignore` 或清理。
- [ ] **依最新 `prepare_transformer_dataset_all_features.py` 重建張量（如在新環境重跑時）**：已將輸出路徑修正為 `transformer_engine_all_features/`，若要在無既有 `.pt` 檔的新裝置重跑管線，直接執行即可對齊下游腳本。

---

## 3. 開發規範、執行環境與跨裝置注意事項

### Python 執行環境
- 本專案預設且鎖定使用專案內建 `.venv`（**Python 3.12.13**，由 `pyproject.toml`、`uv.lock` 與根目錄 `.python-version` (`3.12`) 管理）。
- **預設執行指令**：一律優先使用 `uv run --no-sync python`（或直接呼叫 `.venv\Scripts\python.exe`），已開箱備齊 `torch`、`mediapipe`、`opencv-python`、`librosa`、`statsmodels`、`funasr` 等完整相依。
- **避免使用系統全域 `py` 或 `python`**：在主要開發機上，`py` 預設指向系統 Python 3.14.6（缺少核心 ML／音視訊套件），而 `python` 會撞到 WindowsApps 空 stub。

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
- **外置裝置說明（`D:\`）**：`D:\NewReels`、`D:\reelsData`、`D:\hf_models` 位於使用者的隨插即用外置硬碟；平常未插上時 `Test-Path D:\...` 為 `False` 屬正常現象，**切勿因此擅自修改 `config.py` 路徑**。

### 影片編號規則與每月增量更新指令
- **時間升冪編號規範（自 2026-12-07 起）**：所有帳號影片一律依 `timestamp` **升冪排序**（`video_001` 為最早期影片，`video_N` 為最新影片）；每月增量新增之合格影片將接續 `video_{N+1:03d}` 往後遞增。
- **每月手動增量更新指令**（先 `--dry-run` 預覽視窗與批次，確認後移除 `--dry-run` 執行）：
  - 預覽：`uv run --no-sync python dataCurator/batch_scrape_and_curate.py --month 2026-10 --dry-run`
  - 實跑：`uv run --no-sync python dataCurator/batch_scrape_and_curate.py --month 2026-10`（未傳 `--month` 時自動回推兩個自然月，例如 12 月 1 日預設鎖定 `10-01` 至 `10-31`）。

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

### 2026-12-12 (續) — 移除 Colab 端 Concat 關聯並升級全 33 項特徵時間線互動 GUI
- **基準 Commit**：`da61286`（接續同日稍早 Colab 初版工作區）
- **完成項目**：
  - `crossModalTransformer/diagnose_reel_video.py`：將 `concat_edit_guide` 匯入改為可選（缺檔時安全降級為 `None`），並保留本機 CLI 預設行為。
  - 全面升級 `crossModalTransformer/colab_viewer.py`（移除所有 Concat 參考，對齊並強化原版桌面 GUI 的時間軸特徵檢視能力）：
    1. `_build_payload()` 納入 `good_std` 與 `feature_polarity`，移除 `concat_summary` 與處方分頁的 Concat 區塊。
    2. 全圖表支援**滑鼠懸停十字準線與浮動數值 Tooltip**、**標題列即時當前秒數讀數**、**Canvas 點擊與拖曳時間軸 Scrubbing**、獨立時間拉桿與鍵盤快捷鍵（空白鍵播放/暫停、左右方向鍵 ±1s）。
    3. 右側擴充為 **6 大互動分頁**：除原有總覽、視覺光影 8 項、臉部微表情 5 區、聲學語意 5 項與診斷處方清單外，新增「**全 33 項特徵數值**」分頁（含分群下拉選單放大檢視任一特徵時間線與 `GOOD mean ± 1 SD` 參考帶，以及可依模態篩選並隨影片秒數即時更新的 33 特徵數值表）。
  - 精簡重構 `crossModalTransformer/diagnose_reels_colab.ipynb`（6 個結構化 Cell）：移除所有 Concat 匯入／開關／表格／JSON 打包項目；Cell 2 改用 `cv2.VideoCapture` 直接探測影片資訊；Cell 3 執行診斷後即時匯出 `*_feature_timeline.csv` 並啟動 6 分頁互動 GUI；Cell 4 展示全 33 項特徵統計摘要與逐秒時間軸預覽表；Cell 5 打包 `.json`、`.png`、`*_feature_timeline.csv` 與互動式 `.html` 為 `.zip`。
- **主要異動檔案**：
  - `crossModalTransformer/diagnose_reel_video.py`（`concat_edit_guide` 改為可選匯入）
  - `crossModalTransformer/colab_viewer.py`（移除 Concat 並升級 6 分頁時間線特徵數值 GUI）
  - `crossModalTransformer/diagnose_reels_colab.ipynb`（更新為 6 Cell 無 Concat 版本並匯出 `*_feature_timeline.csv`）
  - `AGENTS.md`（同步更新）
- **驗證結果**：
  - `uv run --no-sync python -m py_compile crossModalTransformer/diagnose_reel_video.py crossModalTransformer/colab_viewer.py` 通過（exit code 0）。
  - 無 Concat 稽核通過：`colab_viewer.py` 含 0 筆 `concat`；`diagnose_reels_colab.ipynb` 僅於呼叫 `diagnose_video` 關閉旗標處傳入 `export_concat_guide=False`，無任何 Concat UI、匯入或表格。
  - `diagnose_reels_colab.ipynb` 結構與 AST 檢查通過：`nbformat=4`、共 `6` 個 cell，所有程式碼 cell 皆通過 `ast.parse`。
  - 端到端測試（`D:\NewReels\aranthnh\video_001.mp4` → `<scratch>\colab_gui_v2_test`，`export_concat_guide=False`）通過：`out_concat_json` 為 `None` 且未產出 `*_concat_guide.json`；`video_001_interactive_report.html`（`857,253` bytes）含 `<video`、`data:video/mp4;base64,`、`rd-tooltip`、完整 6 大分頁（含 `全 33 項特徵數值`）、33 維 `good_std` 與 `NEUTRAL (Middle 50%)`（`T=18`）內嵌 JSON，且 HTML 內不含 `concat`。
- **給下一位 Agent 的交接備忘**：
  - 本機 CLI (`diagnose_reel_video.py`) 仍預設維持 `concat_edit_guide` 匯出相容性；Colab 版則完全獨立且不產生 Concat 檔案。推送至 GitHub `main` 後即可直接於 Colab 以 `github` 模式開啟。

### 2026-12-12 — 建置 Google Colab 版 `diagnose_reels` 互動式診斷工具與瀏覽器儀表板
- **基準 Commit**：`da61286`（接續工作區既有 `concat_edit_guide.py` 與 `diagnose_reel_video.py` 改動）
- **完成項目**：
  - 產生輕量級 GOOD-tier 基準快取 `crossModalTransformer/transformer_engine_all_features/good_tier_baseline.json`（自 `transformer_multimodal_dataset_all_features.pt` 萃取 `750` 支 GOOD 影片、`47,625` 幀，將載入體積由 27.7 MB 縮減為 ~2 KB 且數值完全一致）。
  - 重構並強化 `crossModalTransformer/diagnose_reel_video.py`（100% 向下相容既有 CLI）：
    1. 新增 `GOOD_BASELINE_PATH` 與 `load_good_tier_baseline()` 優先讀取 `good_tier_baseline.json` 並保留 `.pt` 與 `norm` 回退。
    2. 新增 `configure_cjk_matplotlib_font()` 自動掃描註冊 Linux/Colab Noto CJK 字型，避免靜態診斷圖出現中文方框。
    3. 將完整診斷管線抽出為 `diagnose_video(...) -> dict` 公開函式，於缺失檔案時拋出乾淨 `FileNotFoundError`，並維持 `main()` 原有 CLI 參數與輸出行為。
  - 新增瀏覽器／Colab 原生互動式診斷儀表板模組 `crossModalTransformer/colab_viewer.py`：
    - 實作 `prepare_web_preview_mp4()`（經 `ffmpeg` 轉碼 `yuv420p` + `+faststart` 緊湊預覽，失敗時小檔 MP4 直接回退）、`build_interactive_html()` 與 `render_colab_dashboard()`。
    - 零外部 CDN 依賴，提供深色雙欄介面：左側內嵌 HTML5 `<video>` 播放器、播放控制列、即時狀態徽章與逐秒多維度修改建議；右側 5 大互動分頁（總覽圖表、視覺光影 8 項、臉部微表情 5 區、聲學與語意 5 項、診斷處方清單），支援 Canvas 點擊跳轉、黃色時間指針同步與處方卡片一鍵跳轉。
  - 新增 `crossModalTransformer/diagnose_reels_colab.ipynb`（7 個結構化 Cell）：支援 GitHub（含 Colab Secret `GITHUB_TOKEN` 選項）／Google Drive／本機載入、上傳／Drive／URL 影片輸入、Colab `#@param` 滑桿調整門檻、靜態圖與互動式儀表板內嵌顯示、pandas 結構化診斷與 Concat 指引表格，以及 `.zip` 完整報告下載。
- **主要異動檔案**：
  - `crossModalTransformer/transformer_engine_all_features/good_tier_baseline.json`（新增）
  - `crossModalTransformer/diagnose_reel_video.py`（重構抽出 `diagnose_video`、新增 `configure_cjk_matplotlib_font` 與 JSON baseline 優先讀取）
  - `crossModalTransformer/colab_viewer.py`（新增）
  - `crossModalTransformer/diagnose_reels_colab.ipynb`（新增）
  - `AGENTS.md`（同步更新）
- **驗證結果**：
  - `uv run --no-sync python -m py_compile crossModalTransformer/diagnose_reel_video.py crossModalTransformer/colab_viewer.py crossModalTransformer/concat_edit_guide.py` 通過（exit code 0）。
  - `load_good_tier_baseline()` 數值一致性檢查通過：`good_tier_baseline.json` 與 `transformer_multimodal_dataset_all_features.pt` 之均值與標準差 `np.allclose(..., atol=1e-6)` 皆為 `True`。
  - `crossModalTransformer/diagnose_reels_colab.ipynb` 結構與 AST 檢查通過：`nbformat=4`、共 `7` 個 cell，所有程式碼 cell 皆通過 `ast.parse`。
  - 端到端 API 與互動式 HTML 驗證（`D:\NewReels\aranthnh\video_001.mp4` → `<scratch>\colab_e2e_test`）通過：成功產出 `video_001_diagnostic.json`、`video_001_diagnostic.png`、`video_001_concat_guide.json` 與 `video_001_interactive_report.html`（`841,674` bytes，含 `<video`、`data:video/mp4;base64,`、5 大分頁與完整可解析 JSON，`NEUTRAL (Middle 50%)`、`T=18`、`segments=5`）。
  - CLI 向下相容性檢查（`uv run --no-sync python crossModalTransformer/diagnose_reel_video.py "D:\NewReels\aranthnh\video_001.mp4" --no-gui --out-dir <scratch>\cli_test`）通過（exit code 0），且產出之 `video_001_diagnostic.json` 與 API 結果完全一致。
- **給下一位 Agent 的交接備忘**：
  - 若使用者要在 Google Colab 直接以 `source_mode = "github"` 開啟執行，記得須先將新增／修改的檔案（含 `concat_edit_guide.py`、`colab_viewer.py`、`good_tier_baseline.json`、`diagnose_reels_colab.ipynb` 與更新後的 `diagnose_reel_video.py`）commit 並 push 至 GitHub `main` 分支；推送前若先將資料夾上傳 Google Drive，則可在 Notebook Cell 1 選擇 `google_drive` 模式直接執行。

### 2026-12-11 — 新增 Concat AI 剪輯指引定製 JSON 匯出（對齊本地 `concat` MCP 工具鏈）
- **基準 Commit**：`da61286`
- **完成項目**：
  - 新增 `crossModalTransformer/concat_edit_guide.py`（獨立 CLI 轉換器 + `diagnose_reel_video.py` 共用匯出模組），依本地 `concat` MCP 實測目錄（`effects_list` 與工具 schema）產出 `reels-concat-guide/1.0` 格式之 `*_concat_guide.json`：
    1. 納入 `source_video`（`fps`、`width`、`height`、`aspect_ratio`、`exact_duration_sec`、`face_valid_ratio`）、`transformer_summary`、`ai_editing_policy`（含 `concat_conventions` 與已驗證套件上下限：如 `concat.adjust.temperature` 基準 6500K 越低越暖、`keyframe_set.at` 為 `0..1` 片段相對比例、`effect_layer_add` 後需接 `clip_update`）。
    2. 全片性視覺／音訊瑕疵自動升格與去重：當視覺（`0..7`）或音訊（`28, 32`）瑕疵影響時長 `>= 70%` 或已列於 `global_issues`，自動升格至 `global_adjustments`（映射為保守 `concat.adjust`、`concat.vibrance`、`concat.loudness`、`concat.enhance-voice` 參數）並自局部段落去重，避免洗版重複建議。
    3. 統一依時間順序產出 `timeline_actions`（含 `hook_reinforcement`、`broll_cutaway`、`cognitive_load_callout`、`audio_emphasis`、`local_color_grade`、`visual_rhythm_punch_in`），提供 `primary_edit` 與 `fallback_edit` 的 `concat` 工具參數模板，以及 `keep_aroll_anchors`／`top_peak_moments` 與 `second_level_telemetry`。
    4. 相容新版與舊版 `*_diagnostic.json`（缺 `diagnostic_segments` 時自動由 `broll_schedule` 合成動作區段）。
  - 整合至 `crossModalTransformer/diagnose_reel_video.py`：預設同步寫出 `<out-dir>/<stem>_concat_guide.json`，並新增 `--concat-out` 與 `--no-concat-guide` 參數。
- **主要異動檔案**：
  - `crossModalTransformer/concat_edit_guide.py`（新增）
  - `crossModalTransformer/diagnose_reel_video.py`（整合 `build_concat_edit_guide` 與 CLI 參數）
  - `AGENTS.md`（同步更新）
- **驗證結果**：
  - `uv run --no-sync python -m py_compile crossModalTransformer/concat_edit_guide.py crossModalTransformer/diagnose_reel_video.py` 通過（exit code 0）。
  - 既有診斷報告離線轉換測試通過（新版 `video_001_diagnostic.json` → `actions=13, anchors=7`，舊版 `video_004_diagnostic.json` → `actions=5, anchors=5`，舊版 `video_007_diagnostic.json` → `actions=2, anchors=3`），全數通過 `reels-concat-guide/1.0` schema 與 `concat` 套件參數邊界檢查。
  - 端到端實測 `uv run --no-sync python crossModalTransformer/diagnose_reel_video.py "D:\NewReels\aranthnh\video_001.mp4" --no-gui --out-dir <scratch>\e2e_test` 通過（exit code 0），正確產出 `video_001_diagnostic.json`、`video_001_diagnostic.png` 與 `video_001_concat_guide.json`（`NEUTRAL`, `fps=30.0`, `720x1280`, `face_valid_ratio=1.0`, `actions=5`, `anchors=1`）；並驗證 `--no-concat-guide` 可正確略過指引檔產出。
- **給下一位 Agent 的交接備忘**：
  - 執行 `diagnose_reel_video.py` 時會自動同步產生 `*_concat_guide.json` 供 `concat` AI 剪輯代理讀取；既有 `*_diagnostic.json` 亦可用 `uv run --no-sync python crossModalTransformer/concat_edit_guide.py <path_to_diagnostic.json>` 離線轉換。

### 2026-12-07 — Semantic v2 三模態顯著性與特徵貢獻度分析（HC3 OLS + Exact Shapley $R^2$ + 5-Fold 非線性排列重要度）
- **基準 Commit**：`e9c345d`（接續升冪重排與每月增量爬蟲工作區）
- **完成項目**：
  - 查核確認既有 `crossModalAnalysis/tri_factor_results/` 仍使用 v1 音訊語意數值（`tri_modal_master_dataset.csv` 內 `aud_mean_semantic_score` 抽樣 10/10 筆與 `dual_stream_audio_saliency_all_records.json` v2 不一致），且僅含 12 個粗粒度指標。
  - 新增 `crossModalAnalysis/analyze_tri_modal_semantic_v2.py`（非破壞性輸出至 `crossModalAnalysis/tri_factor_results_semantic_v2/`）：
    1. 以 `transformer_multimodal_dataset_semantic_v2.pt` 重算 Semantic v2 Mask-Aware 視聽協同指標（`N=2992` 有效臉部同步）。
    2. 整合四大模態 40 個無共線性指標（Visual=6、Facial_QC=5、Audio_Semantic_v2=26、CrossModal_Sync=3；剔除複合重複項後最大 Centered VIF = `7.58`）。
    3. 針對 6 大應變數執行對照分析：受控 12 特徵 v1 vs v2、40 特徵全量 HC3 OLS、Pratt 方差拆解 % 與半偏 $\Delta R^2$、Within-Creator 固定效應（帳號去均值 + cluster SE）、Exact 4-Block Modality Shapley $R^2$，以及 5-Fold OOF `HistGradientBoosting` 排列重要度（10 repeats）。
- **主要異動檔案**：
  - `crossModalAnalysis/analyze_tri_modal_semantic_v2.py`（新增）
  - `crossModalAnalysis/tri_factor_results_semantic_v2/`（新增 `tri_modal_semantic_v2_master_dataset.csv`、`tri_modal_semantic_v2_feature_matrix.csv`、`tri_modal_semantic_v2_modality_shapley.csv`、`tri_modal_semantic_v2_nonlinear_importance.csv`、`tri_modal_semantic_v2_report.txt`、`tri_modal_semantic_v2_summary_charts.png`）
  - `AGENTS.md`（同步更新）
- **驗證結果**：
  - 全庫 66 支 `.py` 通過 `py_compile` 與 AST 稽核（`compile_err=0, shebang_err=0, syspath_err=0`）。
  - `analyze_tri_modal_semantic_v2.py` 執行成功（exit code 0，`N=2996`）：
    - $R^2$ 提升（v1 12F → v2 全量 40F）：`video_quality_score` `0.0539 → 0.1208`、`log_clr_permille` `0.0462 → 0.1220`、`log_srv_bps` `0.0392 → 0.0921`、`log_erv_bps` `0.0213 → 0.0707`、`log_slr_permille` `0.0246 → 0.0661`、`log_vfr` `0.0157 → 0.0375`。
    - Exact Shapley $R^2$ 模態貢獻佔比（`video_quality_score`）：`Audio_Semantic_v2` **60.2%**、`Visual` **34.9%**、`Facial_QC` **3.2%**、`CrossModal_Sync` **1.7%**（各目標中 `Audio_Semantic_v2` 佔 48.1%–72.7%）。
    - 非線性 5-Fold OOF（`HistGradientBoosting`）：`video_quality_score` OOF $R^2 = 0.1680$；`GOOD vs BAD` Video-CV AUC = `0.7727`（`Acc=69.03%`）、Account-Group CV AUC = `0.6244`（`Acc=58.11%`），顯示 `Facial_QC`（`qc_eyes_duchenne_dt_mean` #2、`qc_nasolabial_shear_dt_mean` #4）具明顯非線性區辨貢獻。
- **給下一位 Agent 的交接備忘**：
  - 原 `crossModalAnalysis/tri_factor_results/` 刻意保留為 v1 對照基準；所有 Semantic v2 計量與特徵貢獻表皆位於 `crossModalAnalysis/tri_factor_results_semantic_v2/`。

### 2026-12-07 — 全庫影片時間升冪重新編號（3,000 支）與每月增量爬蟲／審查升級
- **基準 Commit**：`e9c345d`（接續前次未提交 `semantic_v2_experiments` 工作區改動）
- **完成項目**：
  - **全庫時間升冪重新編號遷移（`dataProcessing/reindex_videos_ascending.py`）**：
    - 預檢並保存完整可逆映射檔 `dataProcessing/video_reindex_mapping.json` 後，將 174 帳號（2,911 支實際更名、27,000 個檔案含 9 種後綴）由時間降冪改為**時間升冪**（`video_001` 最舊 → `video_N` 最新）。
    - 透過前 512–1024 bytes 標頭位元組就地更新（O(1)）同步修正 6 種單片 JSON 表頭，並同步更新 `D:\reelsData\*.json`、`reelsData\*.json`、3 份總表 JSON（`reels_classification_summary.json`、`dual_stream_audio_saliency_all_records.json`、`multimodal_transformer_dataset_manifest.json`）、8 份有效下游 CSV 與 3 份 PyTorch `.pt` 資料集（保持既有訓練／驗證順序）。
    - 確認 `videoProcessing/head_yaw_analysis/head_yaw_video_dataset.csv`（1,339 筆）為舊版剪枝前遺留快照（`0/1106` 筆 `quality_score` 吻合現行 3,000 筆資料），已排除於自動更新外（有需要可重跑 `analyze_head_yaw.py` 重建）。
  - **升級 `dataCurator/` 每月增量採集與升冪入庫（零重複扣款設計）**：
    - 升級 `batch_scrape_and_curate.py`、`scrape_reels_Apify.py`、`curate_reels_with_trascript.py`：改用官方 Apify 參數 `onlyPostsNewerThan` 與 `skipPinnedPosts=True`、支援 `--batch-size 20` 合併呼叫、預設視窗自動回推兩個自然月（`--month YYYY-MM`）、自動推算批次最小 `effective_onlyPostsNewerThan`、建立 `dataCurator/scrape_state.json` 記錄 `completed_windows` 與 `rejected_ids`、結合 `id / shortCode / timestamp` 三重去重，並以升冪排序接續 `video_{N+1:03d}` 同步寫入 `D:\reelsData` 與 `reelsData/`。
- **主要異動檔案**：
  - `dataProcessing/reindex_videos_ascending.py`（新增）、`dataProcessing/video_reindex_mapping.json`（新增映射紀錄）
  - `dataCurator/batch_scrape_and_curate.py`、`dataCurator/scrape_reels_Apify.py`、`dataCurator/curate_reels_with_trascript.py`（升級）
  - `D:\NewReels\*\*`（27,000 檔）、`D:\reelsData\*.json`（174 檔）、`reelsData\*.json`（174 檔）
  - `dataProcessing/reels_classification_summary.json`、`audioProcessing/dual_stream_audio_saliency_all_records.json`、`crossModalAnalysis/multimodal_dataset/multimodal_transformer_dataset_manifest.json`、8 份下游 `.csv`、3 份 `.pt` 資料集
  - `AGENTS.md`（同步更新）
- **驗證結果**：
  - `uv run --no-sync python dataProcessing/reindex_videos_ascending.py --verify-only` 通過（exit code 0）：`total_accounts=174, ascending_accounts=174, total_videos=3000, error_count=0`（3,000 支皆驗證 `record_id` 與檔案表頭 100% 吻合）。
  - `uv run --no-sync python dataProcessing/check_video_vs_data.py` 通過（exit code 0）：`JSON 紀錄總筆數: 3000`、`實體有效影片總數: 3000`、`總差額: +0`（`discrepancy_accounts_count=0`）。
  - `dataCurator/batch_scrape_and_curate.py --month 2026-10 --dry-run`、`scrape_reels_Apify.py --dry-run`、`curate_reels_with_trascript.py --help` 皆無誤執行（0 網路請求，正確掃描 174 帳號分為 9 batches，輸出 `onlyPostsNewerThan: "2026-10-01"`、`skipPinnedPosts: true`）。
  - 全專案 65 支 `.py` 通過 `py_compile` 與 AST 稽核（`compile_err=0, shebang_err=0, syspath_err=0`）。
- **給下一位 Agent 的交接備忘**：
  - 資料庫已全面轉為時間升冪（`video_001` 最舊），未來任何新抓入庫的影片皆會自動接在 `video_N` 之後；請勿再使用舊的 `reverse=True` 降冪假設。
  - 若要執行每月增量爬蟲，務必先以 `--dry-run` 確認目標視窗與批次再實跑，且測試切勿省略 `--dry-run` 以免消耗使用者的 Apify tokens。

### 2026-12-06 — 全專案腳本完整性稽核、Semantic v2 3 分類／二分類對照與增強版混合 Transformer 提升實驗
- **基準 Commit**：`e9c345d`
- **完成項目**：
  - **全專案 61 支 `.py` 腳本完整性稽核與修復**：
    1. 修復 25 支子目錄腳本缺失 `PROJECT_ROOT` `sys.path` 引導的問題，確保皆可不依賴 `PYTHONPATH=.` 直接執行。
    2. 修復 `crossModalTransformer/train_transformer_all_features.py` 第 1 行 shebang 前多餘 4 空白。
    3. 修復 `crossModalTransformer/feature_pruning.py` 第 98–99 行重複 `self.norm2(src)` 與第 503 行表格 `Min Val Loss` 欄位誤印為 `val_loss_at_best_acc` 的問題。
  - **非破壞性建置 Semantic v2 多模態資料集**（`crossModalTransformer/prepare_transformer_dataset_semantic_v2.py`）：
    - 在唯讀模式（不改動 `D:\NewReels` 任何視音訊檔與既有 `.npz`／`.pt`）下，保留原 `transformer_multimodal_dataset_all_features.pt` 的 3,000 支影片順序，替換並擴充 `*_audio_saliency.json` 與 `*_semantic.json` 逐秒與影片級特徵，輸出 `time_series`（33D）、`time_series_41d`（41D = `V8+Q20+A13_v2`）、`global_semantic_29d`（29D）與無洩漏單片衍生跨模態統計 `global_derived_features`（143D）。
  - **受控 Vanilla Transformer 前後對照**（`crossModalTransformer/benchmark_semantic_v2.py`，與 v1 同架構／`seed=42`／80:20 分割）：
    - 3 分類：`v2_vanilla_33d` Val Acc `54.67%`（vs v1 33D `53.17%`），`v2_vanilla_22d` `54.00%`，`v2_vanilla_14d` `53.67%`。
    - 二分類（GOOD vs BAD）：`v2_vanilla_binary_33d` AUC `0.7953`（vs v1 14D `0.7683`），`v2_vanilla_binary_41d` Acc `73.00%`（峰值 `75.00%`）、AUC `0.7923`。
  - **設計並驗證 `EnhancedReelsTransformer`（不改動原有資料庫下提升準確率）**（`crossModalTransformer/train_enhanced_transformer_v2.py`）：
    - 結合顯式 `face_valid_mask` 通道、模態門控投影、多尺度 Conv1d Stem（`k=3,5`）於降採樣前提取 1-Hz Hook-5s / Tail-5s、Stride-2 時序降採樣、Pre-LN Transformer、注意力統計池化（Mean + Std）、正則化雙分支全域語境門控融合、訓練期序列表徵增強（Span Masking + Channel Dropout + Jitter）、Multi-Task 輔助監督（3 分類 Ordinal BCE 推論機率融合 + `quality_score` SmoothL1）與 EMA。
- **主要異動檔案**：
  - `crossModalTransformer/prepare_transformer_dataset_semantic_v2.py`（新增）
  - `crossModalTransformer/benchmark_semantic_v2.py`（新增）
  - `crossModalTransformer/train_enhanced_transformer_v2.py`（新增）
  - `crossModalTransformer/semantic_v2_experiments/`（新增資料集、最佳模型權重、`vanilla_v2_comparison.json`、`semantic_v2_benchmark_report.json`、`semantic_v2_comparison.png`）
  - `crossModalTransformer/train_transformer_all_features.py`、`crossModalTransformer/feature_pruning.py` 及跨模組 25 支 `.py` 腳本（修復完整性問題）
  - `.python-version`（新增 `3.12`）與 `AGENTS.md`（同步更新）
- **驗證結果**：
  - 全專案 64 支 `.py` 檔通過 `py_compile` 與 AST 稽核（編譯錯誤 `0`、shebang 錯誤 `0`、缺失 `sys.path` `0`）；確認 `D:\NewReels` 既有 `.npz`／`.json` 與舊版 `.pth` 檔未被覆寫。
  - **80/20 Holdout（`seed=42`）**：
    - 3 分類：`E3_hybrid_41d_sem29` 達 `Val Acc=54.33%`, `Macro-F1=0.4764`（vs v1 14D `53.83% / 0.4710`）；`E6_hybrid_41d_full_global` 達 `Macro-F1=0.4919`。
    - 二分類：`E3_hybrid_41d_sem29` 達 `Acc=74.33%`, `AUC=0.8141`, `F1=0.7200`；`E6_hybrid_41d_full_global` 達 `Acc=73.67%`, `AUC=0.8225`（3-Seed 集成達 `AUC=0.8250`，較 v1 14D `0.7683` 提升 `+0.0567`）。
  - **5-Fold Stratified Video-CV**：
    - 3 分類：v1 14D `53.67% (F1=0.4434)` → v2 14D `54.97% (F1=0.4760)` → **Enhanced `E3` `55.40% (F1=0.5058)`**（Acc `+1.73%`、Macro-F1 `+0.0624`）。
    - 二分類：v1 14D `70.47% (AUC=0.7714)` → v2 14D `71.13% (AUC=0.7710)` → **Enhanced `E6` `75.53% (AUC=0.8085, F1=0.7573)`**（Acc `+5.06%`、AUC `+0.0371`）。
  - **5-Fold Account-Group CV（未見創作者）**：
    - 3 分類：v1 14D `50.20% (F1=0.2941)` → v2 14D `50.24% (F1=0.2939)` → **Enhanced `E3` `50.54% (F1=0.3249)`**。
    - 二分類：v1 14D `57.80% (AUC=0.6625)` → v2 14D `59.27% (AUC=0.6565)` → **Enhanced `E6` `61.27% (AUC=0.6719, F1=0.6157)`**（Acc `+3.47%`）。
- **給下一位 Agent 的交接備忘**：
  - 所有 Python 指令一律透過 `uv run --no-sync python`（`.venv` Python 3.12.13）執行，切勿使用全域 `py`（3.14.6）。
  - Semantic v2 Transformer 最佳權重與標準化參數位於 `crossModalTransformer/semantic_v2_experiments/best_enhanced_3class.pth`（`E3_hybrid_41d_sem29`）與 `best_enhanced_binary.pth`（`E6_hybrid_41d_full_global`）；若後續需讓 `diagnose_reel_video.py` 採用新版模型，需將診斷抽特徵函式對齊 `EnhancedReelsTransformer` 與 Semantic v2 欄位。

### 2026-12-04 — 修復廣東話詞典、啟用 FP32 BGE-M3 CLS 編碼並替換全庫 3,000 份 `*_audio_saliency.json`
- **基準 Commit**：`21ed8e3`（接續前次未提交 Semantic Feature Engine v2 工作區改動與使用者詞典編輯）
- **完成項目**：
  - 檢查與修正 `audioProcessing/compute_semantics.py`：
    1. 修復 `import torch` / `AutoModel` / `AutoTokenizer` 被移出 `try ... except ImportError:` 區塊的問題，恢復備援相容性。
    2. 修正廣東話詞典衝突與漏字：移除 `RE_LIST_STRUCT` 與 `RE_FILLER` 重疊的 `然後`（改為 `仲有|跟住`），將 `RE_ACTION_LECTURE` 過寬的單字 `換` 改為 `換成|改換` 並補 `多食|少食|多飲|少飲|試吓`，`RE_SECOND_PERSON` 移除第三人稱 `其他人|其它人` 改為 `家人`，`RE_PAIN_POINT` 修正 0 命中的 `訓唔着` 為 `[瞓訓]唔[着著]` 並補 `脫髮|暗瘡|肚瀉`，`RE_FILLER` 補 `嗰個|即[係系]|咁樣`，`RE_QUESTION` 補 `點解|點樣|有冇|[係系]咪|會唔會|邊個`，`RE_CTA` 補 `讚好|話我知`，`RE_EVIDENCE_AUTH` 補 `中醫`，`RE_HOOK_STRONG` 補 `千祈|唔好|點解|點樣|有冇|[係系]咪|每日`。
    3. 優化 `MultilingualSemanticEncoder`：`_discover_model_candidates()` 略過 `onnx/` 子目錄；CPU 模式啟用全部執行緒（`os.cpu_count() or 8`）、依字串長度升序動態 padding（`batch_size=32, max_length=96`）執行完整 FP32 CLS-pooled BGE-M3，並新增原子存檔與斷點續算短句向量快取（`bge_m3_clause_embeddings_cache.npz`）。
    4. 新增 `update_audio_saliency_json()` 與 `sync_all_audio_saliency_records()`：原位替換 `D:\NewReels\*\*_audio_saliency.json` 的 `semantic_score`（為 `abs_semantic_density`）、重算 `engagement_score`、`per_second_scores` 與 `summary_metrics`（保留原有 ResNet-18 `acoustic_score` 與 `saliency_grad_mean`），附加 v2 逐秒欄位及 `semantic_summary_features`，並同步 `audioProcessing/dual_stream_audio_saliency_all_records.json`（搭配 `--max-videos` 安全防護避免測試時覆寫主總表）。
  - 更新 `audioProcessing/compute_dual_stream_audio_saliency.py`：補齊 `PROJECT_ROOT` `sys.path` 引導，並支援於偵測到同目錄 `*_semantic.json` 時自動採用 `abs_semantic_density` 與 v2 語意／語篇欄位計算雙流顯著性。
- **主要異動檔案**：
  - `audioProcessing/compute_semantics.py`
  - `audioProcessing/compute_dual_stream_audio_saliency.py`
  - `audioProcessing/bge_m3_clause_embeddings_cache.npz`（新增 66,626 句 FP32 BGE-M3 CLS 向量快取，float16 儲存）
  - `audioProcessing/semantic_corpus_centroid.npy`（1,024 維 BGE-M3 全庫語意中心）
  - `audioProcessing/semantic_features_summary.csv`、`audioProcessing/semantic_features_audit_report.txt`、`audioProcessing/semantic_features_comparison.csv`
  - `audioProcessing/dual_stream_audio_saliency_all_records.json`（3,000 筆紀錄與 `tier_group_statistics` 同步更新）
  - `D:\NewReels\*\*_semantic.json` 與 `D:\NewReels\*\*_audio_saliency.json`（全庫 3,000 支影片同步更新／原位替換）
  - `AGENTS.md`：更新進度與交接紀錄。
- **驗證結果**：
  - 以專案 Python 3.12 虛擬環境（`C:\Users\Anthony\Documents\GitHub\reelsAnalyzer\.venv\Reels-Analyzer\python\Scripts\python.exe`，內含 `torch 2.15.0+cpu` + `transformers 5.26.0`）執行 `py_compile` 與 3 影片快取煙霧測試通過（載入 `D:\hf_models\bge-m3 | pooling=cls | cpu`，二次執行 100% 命中快取）。
  - 全庫 3,000 支影片（66,626 句不重複短句）FP32 BGE-M3 計算完畢（耗時 `58.5m`，exit code 0）：替換更新 `3000` 份 `*_audio_saliency.json`（缺漏 `0` 份）並同步 `dual_stream_audio_saliency_all_records.json`（`3000` 筆）。
  - `analyze_semantic_features.py` 稽核結果（GOOD vs BAD, N=1500）：
    - 零變異／退化欄位數：`0`
    - 5-Fold Video-CV：Legacy 8D `AUC = 0.5958 / Acc = 56.00%` → BGE-M3 + 廣東話詞典 Semantic v2 (29D) **`AUC = 0.7039 / Acc = 64.87%`**
    - 5-Fold Account-Group CV（未見創作者）：Legacy 8D `AUC = 0.5256 / Acc = 51.20%` → Semantic v2 (29D) **`AUC = 0.6400 / Acc = 60.47%`**
    - BGE-M3 語意衍生特徵同帳號內顯著性提升：`std_abs_semantic_density (d=-0.3629, within_rho=-0.0666)`、`hook_to_body_novelty (d=-0.2956, within_rho=-0.0652)`、`mean_centered_coherence (within_rho=+0.0541, p=3.06e-03)`。
  - 全庫 Schema 與數值完整性驗證通過（3,000/3,000 份 `*_semantic.json` 皆為 `bge-m3`、非有限值 `0`；3,000/3,000 份 `*_audio_saliency.json` 缺漏鍵 `0`、非有限值 `0`；20/20 抽樣與 `build_multimodal_dataset.py` 的 `(T, 5)` 張量格式完全對齊）。更新後 `dual_stream_audio_saliency_all_records.json` 指標：`mean_semantic_score (d=+0.1035)`、`mean_engagement_score (d=+0.1052)`、`std_engagement_score (d=-0.2021)`。
- **給下一位 Agent 的交接備忘**：
  - `audioProcessing/bge_m3_clause_embeddings_cache.npz` 已快取全部 66,626 句 FP32 計算結果（約百餘 MB）；日後微調正則詞典再重跑 `compute_semantics.py` 將直接 100% 命中快取，數秒即可完成全庫重算與 `*_audio_saliency.json` 更新。
  - 若後續要讓多模態 Transformer 吃到更新後的 `*_audio_saliency.json`，需執行 `crossModalAnalysis/build_multimodal_dataset.py` 重建 `*_multimodal_seq.npz` 及 `crossModalTransformer/prepare_transformer_dataset_all_features.py` 重建 `.pt`。

### 2026-12-04 — 分析與修正語意特徵低分辨力問題（Semantic Feature Engine v2）
- **基準 Commit**：`21ed8e3`
- **完成項目**：
  - 根因定位（經全庫 3,000 支影片定量驗證）：
    1. 單片內 Min-Max 正規化直接抹平跨影片訊號（`max_semantic_density` 退化為常數 `1.0 ± 0.0`、`std_semantic_density` 的 Cohen's `d = -0.048`；移除 Min-Max 後單項升至 `d = -0.363, p < 1e-11`）。
    2. BGE-M3 官方 `1_Pooling/config.json` 為 CLS pooling，但 v1 誤用 mean pooling 且未做領域共同語意中心扣除，導致所有短句餘弦相似度擠在 `0.85–0.88`（同帳號內 `rho = -0.0016, p = 0.93`）。
    3. 5% 影片因無標點導致 `clause_segments <= 3`（最低 1 句），使 `drift = 0.0`、`coherence = 1.0`。
    4. `raw_density` 混合正負相關項自相抵，且 `min(1, sec_tokens/6)` 飽和截斷正常華語語速；同時遺漏繁中口播語篇／修辭／節奏／前 5 秒鉤子訊號，且下游 `compute_dual_stream_audio_saliency.py` 未讀取 `*_semantic.json`。
  - 升級 `audioProcessing/compute_semantics.py` 為 v2：修正 `_detect_pooling_mode()` 讀取 `1_Pooling/config.json`（BGE 預設 CLS）、加入 `ensure_granular_clauses()` 4 秒窗切分、實作兩階段全庫中心去偏誤（`semantic_corpus_centroid.npy`）、移除單片 Min-Max、改用對數非飽和語速 + 確定性全庫 IDF 字元 2/3-gram 編碼（無 `transformers` 時），並完整加入 29 維語意／語篇／修辭／節奏／鉤子特徵。
  - 新增 `audioProcessing/analyze_semantic_features.py`：提供全庫統計（Cohen's `d`、Welch `p`、同帳號內去均值 `within_acc_rho`）與嚴格防洩漏 5-Fold Video-CV / Account-Group CV 基準評測。
- **主要異動檔案**：
  - `audioProcessing/compute_semantics.py`（升級為 Semantic Feature Engine v2）
  - `audioProcessing/analyze_semantic_features.py`（新增基準稽核腳本）
  - `audioProcessing/semantic_features_summary.csv`（全庫 3,000 支影片 v2 摘要）
  - `audioProcessing/semantic_corpus_centroid.npy`、`audioProcessing/semantic_features_audit_report.txt`、`audioProcessing/semantic_features_comparison.csv`（新增產物；保留 `semantic_features_summary_no_minmax.csv` 作為對照基準）
  - `D:\NewReels\*\*_semantic.json`（全庫 3,000 支同步更新為 v2 格式）
  - `AGENTS.md`：更新進度與交接紀錄。
- **驗證結果**：
  - `py_compile` 與單元測試通過（`BGE-M3 pooling=cls`、無標點 20 秒逐字稿正確切分為 5 句）。
  - 以專案 Python 3.12 虛擬環境全量重跑 3,000 支影片（66,626 句不重複短句）並執行 `analyze_semantic_features.py`（exit code 0）：
    - 零變異／退化欄位數：`0`
    - 5-Fold Video-CV（GOOD vs BAD, N=1500）：Legacy 8D `AUC = 0.5958 / Acc = 56.00%` → Semantic v2 (29D) **`AUC = 0.6844 / Acc = 63.53%`**
    - 5-Fold Account-Group CV（未見創作者）：Legacy 8D `AUC = 0.5256 / Acc = 51.20%` → Semantic v2 (29D) **`AUC = 0.6192 / Acc = 58.47%`**
    - 代表性顯著指標（皆於同帳號內亦顯著）：`action_lecture_density (d=-0.3478, within_rho=-0.0581)`、`std_abs_semantic_density (d=-0.3442, within_rho=-0.0657)`、`silence_ratio (d=-0.3064, within_rho=-0.0539)`、`speech_rate_cv (d=-0.2581, within_rho=-0.0564)`、`hook_5s_strength_score (d=+0.2358, within_rho=+0.0527)`、`hook_5s_has_number (d=+0.1917, within_rho=+0.0774)`。
- **給下一位 Agent 的交接備忘**：
  - 本機專案 Python 3.12 虛擬環境未安裝 `transformers` / `pandas` / `sklearn`，因此 `analyze_semantic_features.py` 已設計為純 `numpy` + `scipy` 運作；若後續需把 v2 語意／語篇特徵送入 Transformer 訓練，下一步可更新 `compute_dual_stream_audio_saliency.py` 或直接讓 `prepare_transformer_dataset_all_features.py` 讀取 `*_semantic.json` 的逐秒欄位。

### 2026-12-04 — 修復 `ReelsDiagnosticViewer` 播放鍵秒停 Bug 並優化順向跳幀解碼
- **基準 Commit**：`40f7c0e`（接續前次未提交工作區改動）
- **完成項目**：
  - 根因：`tk.Scale.set()` 會透過 Tcl `after_idle` **非同步**觸發 `command=_on_scrubber_move`，導致原本 `seek_to()` 內同步設還原的 `_suppress_scale_cb` 旗標失效，進而在播放開始數幀後誤呼叫 `pause()`。
  - 改以滑鼠拖曳狀態旗標 `_user_scrubbing` 搭配 `<ButtonPress-1>` / `<ButtonRelease-1>` 事件與 `after_idle(_end_user_scrub)` 控制，徹底隔離程式自動推進時間軸與使用者手動拖曳；同時於 `tk.Scale` 加上 `takefocus=0` 避免搶佔空白鍵／方向鍵焦點。
  - 優化 `_render_video_frame()`：順向播放有小幅掉幀（`1 <= delta <= 10`）時改用 `cap.grab()` 推進後再 `cap.read()`，避免頻繁呼叫 `CAP_PROP_POS_FRAMES` 造成 H.264 關鍵幀尋址卡頓。
- **主要異動檔案**：
  - `crossModalTransformer/diagnose_reel_video.py`：修正 `ReelsDiagnosticViewer` 時間軸回呼邏輯與順向跳幀讀取。
  - `AGENTS.md`：新增本次修正紀錄。
- **驗證結果**：
  - 使用專案 Python 3.12 虛擬環境（`C:\Users\Anthony\Documents\GitHub\reelsAnalyzer\.venv\Reels-Analyzer\python\Scripts\python.exe`）執行 `py_compile` 通過。
  - 以 `D:\NewReels\aranthnh\video_001.mp4` 執行 `ReelsDiagnosticViewer` 播放與拖曳實測（exit code 0）：
    - 播放 1.6s 後：`is_playing=True, current_time=1.617s, last_read_frame=49`
    - 模擬拖曳至 15.0s：`is_playing=False, current_time=15.000s`
    - 從 15.0s 續播 0.6s：`is_playing=True, current_time=15.576s, last_read_frame=467`
- **給下一位 Agent 的交接備忘**：
  - 使用 Tkinter `Scale` 搭配自動播放時間軸時，務必區分使用者事件（`<ButtonPress-1>` / `<ButtonRelease-1>`）與 `Scale.set()` 的非同步 `after_idle` 回呼，避免類似誤暫停問題。

### 2026-12-04 — 升級 `diagnose_reel_video.py` 多維度診斷、繁中特徵名稱與互動式同步播放視窗
- **基準 Commit**：`40f7c0e`
- **完成項目**：
  - 建立索引對齊的 33 維繁體中文特徵詮釋表 `FEATURE_SPECS`（`0..32`）與 `get_feature_spec()`，確保終端機、JSON 報告與桌面 UI 僅顯示人類可讀中文特徵名稱與建議，不暴露內部特徵代號。
  - 新增 `build_multifeature_diagnostics()`：自動抽出全片普遍失分項目（`>= 85%` 時長低於門檻），並於每個需關注時間區段**列出全部需修改的局部特徵**（含均值低於 `--feat-threshold` 或過半秒數失分且區段均值 `< -0.5`），不截斷只留單一瓶頸；當綜合評分 `S(t) < --threshold` 時觸發明確的 B-Roll 切鏡指引。
  - 新增桌面互動式視窗 `ReelsDiagnosticViewer` / `launch_diagnostic_viewer()`（`Tkinter` + `PIL.ImageTk` + `FigureCanvasTkAgg`）：左欄提供原影片預覽、播放／暫停／重播／時間軸拉桿與當前秒數多維度修改提示；右欄提供 5 個分頁（總覽圖表、8 項視覺光影、5 區臉部微表情、5 項聲學與語意、可點擊跳轉的完整診斷處方清單），所有 Magnitude vs Time 圖表皆附同步移動時間指針並支援點擊跳轉；另提供 `--no-gui` 旗標供純無頭執行。
- **主要異動檔案**：
  - `crossModalTransformer/diagnose_reel_video.py`：升級多維度診斷引擎、中文報表／JSON／圖表輸出與 `ReelsDiagnosticViewer` 桌面 GUI。
  - `AGENTS.md`：更新進度與本次交接日誌。
- **驗證結果**：
  - 使用專案 Python 3.12 虛擬環境（`C:\Users\Anthony\Documents\GitHub\reelsAnalyzer\.venv\Reels-Analyzer\python\Scripts\python.exe`）執行 `py_compile` 通過。
  - 以 `D:\NewReels\aranthnh\video_001.mp4` 執行端到端 `--no-gui` 實測（exit code 0）：成功預測 `NEUTRAL`、檢出 2 項全片通用項目與 19 個分段（單段最多同時列出 20–21 項特徵修改處方及 3 段 DP B-Roll 排程），並通過程式化 JSON 稽核（0 筆原始特徵代號外洩、0 筆正 Z-score 誤報）。
  - 執行 `ReelsDiagnosticViewer` 煙霧測試（涵蓋全 5 分頁切換、時間跳轉、播放／暫停切換與資源釋放），`GUI smoke test passed across all 5 tabs!`（exit code 0）。
- **給下一位 Agent 的交接備忘**：
  - 本機專案完整 ML/GUI 套件虛擬環境位於 `C:\Users\Anthony\Documents\GitHub\reelsAnalyzer\.venv\Reels-Analyzer\python\Scripts\python.exe`（系統預設 `py` 未安裝 `torch`/`matplotlib`/`cv2`，且環境中無 PyQt5/PyQt6，GUI 採用 `Tkinter` + `PIL.ImageTk` + `FigureCanvasTkAgg`）。
  - `crossModalTransformer/diagnose_reel_video.py` 目前仍載入 33 維三分類權重（`transformer_engine_all_features/best_reels_transformer.pth`）；若後續需整合 14 維二分類模型（`pruned_binary_14d/`），可沿用 `FEATURE_SPECS` 與 `ReelsDiagnosticViewer` 架構。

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
