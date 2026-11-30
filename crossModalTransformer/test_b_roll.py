import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

# 33維特徵名稱與對應白話修改建議映射
FEATURE_ADVICE_MAP = {
    "vis_dim_0": ("色彩豐富度不足", "提升畫面色彩飽和度或增加背景色彩層次"),
    "vis_dim_1": ("畫面亮度偏低", "拉高曝光度（Exposure）或增加臉部補光"),
    "vis_dim_2": ("臉部立體對比不足", "微調臉部局部對比度或主光角度，避免臉部扁平"),
    "vis_dim_3": ("畫面清晰度/銳利度偏低", "檢查對焦或於後製適度增加銳化（Sharpening）"),
    "vis_dim_4": ("整體飽和度偏低", "適度提高自然飽和度（Vibrance）避免畫面灰暗"),
    "vis_dim_5": ("膚色暖度/氣色偏冷", "調整白平衡色溫（偏暖）或套用健康膚色 LUT"),
    "vis_dim_6": ("人物與背景亮度分離度低", "壓暗背景亮度或增加輪廓光（Rim Light）突出主體"),
    "vis_dim_7": ("全畫面動態對比不足", "調整對比度曲線（S-Curve）增強視覺衝擊力"),
    "eyes_duchenne_mu_p90": ("眼周神態/微笑張力偏弱", "此段眼神較平淡，可考慮切 B-roll 或加強語氣互動"),
    "global_face_dt_mean": ("整體臉部微表情與肢體動態過靜", "說話時頭部與臉部表情過於僵硬，建議增加自然點頭或手勢"),
    "aud_dim_0": ("整體語音韻律能量偏低", "提高人聲響度或增強說話中氣與音量飽滿度"),
    "aud_dim_1": ("缺乏聲學重音/頓挫脈衝", "此處語調較平，建議加入重點音效（SFX）或重音強調"),
    "aud_dim_2": ("該秒語義資訊密度/吸引力偏低", "精簡冗贅字詞，提高該句的資訊密度與金句感"),
    "aud_dim_3": ("前5秒語言鉤子強度不足", "強化開場前5秒的痛點提問或反直覺結論"),
    "aud_dim_4": ("全片語速與節奏起伏過於單調", "調整剪輯節奏（加快氣口剪接）以增加抑揚頓挫"),
}


@dataclass
class SecondDiagnosis:
    second: int
    composite_score: float
    is_composite_fail: bool
    failed_features: List[Dict] = field(default_factory=list)
    suggest_broll: bool = False
    selected_in_schedule: bool = False


class ReelsPrescriptiveAdvisor:
    def __init__(
        self,
        feature_names: List[str],
        importance_weights: np.ndarray,
        good_mean: np.ndarray,
        good_std: np.ndarray,
        direction_signs: np.ndarray = None,
        feat_z_threshold: float = -1.0,
        comp_z_threshold: float = -0.5,
    ):
        """
        feature_names: 長度 33 的特徵名稱列表
        importance_weights: 長度 33 的特徵重要性權重 (會自動歸一化)
        good_mean / good_std: 從 GOOD 影片統計出的 33 維均值與標準差
        direction_signs: +1 代表越高越好，-1 代表越低越好 (預設全為 +1)
        """
        self.feature_names = feature_names
        w = np.maximum(0.0, np.asarray(importance_weights, dtype=np.float64))
        self.weights = w / (w.sum() + 1e-12)
        self.mean = np.asarray(good_mean, dtype=np.float64)
        self.std = np.maximum(1e-6, np.asarray(good_std, dtype=np.float64))
        self.signs = np.ones(len(feature_names)) if direction_signs is None else np.asarray(direction_signs)
        self.feat_z_threshold = feat_z_threshold
        self.comp_z_threshold = comp_z_threshold

    def analyze_video(
        self,
        seq_33d: np.ndarray,
        target_aroll_ratio: float = 0.65,
        min_broll_len: int = 2,
        max_broll_len: int = 5,
        min_aroll_gap: int = 3,
        protect_first_secs: int = 2,
        top_k_issues_per_sec: int = 3,
    ) -> Dict:
        """
        seq_33d: shape (T, 33) 的逐秒特徵張量
        target_aroll_ratio: 用戶希望保留的 A-roll 最低比例 (例如 0.65 = 65%)
        """
        T, D = seq_33d.shape
        assert D == len(self.feature_names), f"特徵維度不符: {D} != {len(self.feature_names)}"

        # 1. 計算方向對齊後的 Z-score 矩陣 (T, 33)
        z_mat = ((seq_33d - self.mean) / self.std) * self.signs
        z_clipped = np.clip(z_mat, -3.0, 3.0)

        # 2. 計算逐秒綜合評分 S(t)
        comp_scores = z_clipped @ self.weights  # (T,)

        diagnoses: List[SecondDiagnosis] = []
        for t in range(T):
            s_t = float(comp_scores[t])
            comp_fail = s_t < self.comp_z_threshold

            # 找出該秒不合格的個別 features，按「重要性 × 落後幅度」排序
            issues = []
            for j in range(D):
                if z_mat[t, j] < self.feat_z_threshold:
                    fname = self.feature_names[j]
                    deficit = float(self.feat_z_threshold - z_mat[t, j])
                    priority = float(self.weights[j] * deficit)
                    issue_title, action_tip = FEATURE_ADVICE_MAP.get(
                        fname,
                        (f"{fname} 指標偏低", f"優化 {fname} 對應之表現（當前 Z={z_mat[t, j]:.2f}）")
                    )
                    issues.append({
                        "feature": fname,
                        "z_score": round(float(z_mat[t, j]), 2),
                        "importance": round(float(self.weights[j]), 4),
                        "priority": round(priority, 4),
                        "issue": issue_title,
                        "suggestion": action_tip,
                    })

            issues.sort(key=lambda x: x["priority"], reverse=True)
            diagnoses.append(
                SecondDiagnosis(
                    second=t + 1,  # 1-based 秒數
                    composite_score=round(s_t, 3),
                    is_composite_fail=comp_fail,
                    failed_features=issues[:top_k_issues_per_sec],
                    suggest_broll=comp_fail,
                )
            )

        # 3. 根據用戶指定的 A-roll 佔比上限，透過動態規劃求解最佳 B-roll 遮蓋窗口
        max_broll_budget = int(np.floor((1.0 - np.clip(target_aroll_ratio, 0.0, 1.0)) * T))
        broll_windows = self._schedule_broll_windows(
            comp_scores=comp_scores,
            budget=max_broll_budget,
            min_len=min_broll_len,
            max_len=max_broll_len,
            min_gap=min_aroll_gap,
            protect_start=protect_first_secs,
        )

        # 回填最終排程結果
        broll_secs = 0
        for start_idx, end_idx, _ in broll_windows:
            for idx in range(start_idx, end_idx):
                diagnoses[idx].selected_in_schedule = True
                broll_secs += 1

        actual_aroll_ratio = (T - broll_secs) / max(1, T)

        return {
            "duration_sec": T,
            "target_aroll_ratio": target_aroll_ratio,
            "actual_aroll_ratio": round(actual_aroll_ratio, 3),
            "broll_total_sec": broll_secs,
            "broll_windows": [
                {"start_sec": s + 1, "end_sec": e, "duration": e - s, "gain": round(g, 3)}
                for s, e, g in broll_windows
            ],
            "second_by_second": diagnoses,
        }

    def _schedule_broll_windows(
        self,
        comp_scores: np.ndarray,
        budget: int,
        min_len: int,
        max_len: int,
        min_gap: int,
        protect_start: int,
    ) -> List[Tuple[int, int, float]]:
        """動態規劃：在 B-roll 總秒數 <= budget 與最小間隔約束下，最大化覆蓋的低分收益"""
        T = len(comp_scores)
        if budget < min_len or T <= protect_start:
            return []

        # 只有綜合分低於 comp_z_threshold 的秒數才具有正的 B-roll 替換收益
        gain_per_sec = np.maximum(0.0, self.comp_z_threshold - comp_scores)
        gain_per_sec[:protect_start] = -1e6  # 保護開頭秒數不被遮蓋

        # dp[t][b] = 在前 t 秒內使用不超過 b 秒 B-roll 的最大收益
        dp = np.zeros((T + 1, budget + 1), dtype=np.float64)
        choice = [[None] * (budget + 1) for _ in range(T + 1)]

        for t in range(1, T + 1):
            for b in range(budget + 1):
                # 選項 1：第 t 秒保持 A-roll
                dp[t][b] = dp[t - 1][b]
                choice[t][b] = ("keep", t - 1, b)

                # 選項 2：以第 t 秒作為一段長度 L 的 B-roll 結尾 [t-L, t)
                for L in range(min_len, min(max_len, t, b) + 1):
                    start = t - L
                    if start < protect_start:
                        continue
                    seg_gain = float(gain_per_sec[start:t].sum())
                    if seg_gain <= 0.0:
                        continue
                    prev_t = max(0, start - min_gap)
                    cand_val = dp[prev_t][b - L] + seg_gain
                    if cand_val > dp[t][b] + 1e-9:
                        dp[t][b] = cand_val
                        choice[t][b] = ("broll", prev_t, b - L, start, t, seg_gain)

        # 回溯最佳 B-roll 區間
        windows = []
        cur_t, cur_b = T, budget
        while cur_t > 0 and choice[cur_t][cur_b] is not None:
            step = choice[cur_t][cur_b]
            if step[0] == "keep":
                cur_t, cur_b = step[1], step[2]
            else:
                _, prev_t, prev_b, s_idx, e_idx, g = step
                windows.append((s_idx, e_idx, g))
                cur_t, cur_b = prev_t, prev_b

        windows.reverse()
        return windows