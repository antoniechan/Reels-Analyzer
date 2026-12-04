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

### 進行中／待辦與潛在後續任務
- [ ] **將更新後的 `*_audio_saliency.json` 重新打包進 `*_multimodal_seq.npz` 與 Transformer `.pt`（視後續訓練需求決定）**：目前已更新全庫 3,000 份 `*_audio_saliency.json` 與 `dual_stream_audio_saliency_all_records.json`；若要讓多模態 Transformer 吃到新版 `semantic_score` 與 `engagement_score`，下一步需重跑 `crossModalAnalysis/build_multimodal_dataset.py` 與 `crossModalTransformer/prepare_transformer_dataset_all_features.py`（亦可進一步將 29D 語意／語篇特徵顯式接進時序特徵表）。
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
