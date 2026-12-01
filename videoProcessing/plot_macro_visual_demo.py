import argparse
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 確保無論從專案根目錄或 videoProcessing 子目錄執行都能找到 config
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from config import VIDEO_PROC_DIR
    DEFAULT_MODEL_PATH = str(VIDEO_PROC_DIR / "face_landmarker.task")
except ImportError:
    DEFAULT_MODEL_PATH = str(Path(__file__).resolve().parent / "face_landmarker.task")

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def ensure_model_exists(model_path):
    if not os.path.exists(model_path):
        print(f"找不到模型檔案 {model_path}，正在自 Google 下載...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print("模型下載完成！")


def detect_face_bbox_and_mask(frame_bgr, model_path):
    """使用 MediaPipe FaceLandmarker 取得精準人臉凸包遮罩與邊界框"""
    ensure_model_exists(model_path)
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )

    face_mask = np.zeros((h, w), dtype=np.uint8)
    bbox = None

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        res = landmarker.detect(mp_image)
        if res.face_landmarks:
            lms = res.face_landmarks[0][:468]
            pts = np.array([[int(lm.x * w), int(lm.y * h)] for lm in lms], dtype=np.int32)
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(face_mask, hull, 255)
            x, y, bw, bh = cv2.boundingRect(hull)
            bbox = (x, y, x + bw, y + bh)

    if bbox is None:
        # 若無偵測到人臉，使用中央安全區域作為後備
        x1, y1, x2, y2 = int(w * 0.30), int(h * 0.18), int(w * 0.70), int(h * 0.55)
        face_mask[y1:y2, x1:x2] = 255
        bbox = (x1, y1, x2, y2)

    return face_mask, bbox


def build_foreground_mask(frame_bgr, face_bbox):
    """使用 GrabCut 結合人臉先驗位置分割前景講者與背景"""
    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)

    fx1, fy1, fx2, fy2 = face_bbox
    fw, fh = fx2 - fx1, fy2 - fy1

    # 擴展人臉框至上半身人物前景區域
    rect_x1 = max(1, fx1 - int(fw * 0.9))
    rect_y1 = max(1, fy1 - int(fh * 0.35))
    rect_x2 = min(w - 2, fx2 + int(fw * 0.9))
    rect_y2 = min(h - 2, min(h - 2, fy2 + int(fh * 2.6)))
    rect = (rect_x1, rect_y1, max(10, rect_x2 - rect_x1), max(10, rect_y2 - rect_y1))

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(frame_bgr, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == 2) | (mask == 0), 0, 255).astype("uint8")
    except cv2.error:
        fg_mask = np.zeros((h, w), np.uint8)
        fg_mask[rect_y1:rect_y2, rect_x1:rect_x2] = 255

    # 確保人臉區域一定屬於前景
    fg_mask[fy1:fy2, fx1:fx2] = 255
    return fg_mask


def compute_macro_visual_panels(frame_bgr, model_path):
    """計算 4 個展示面板與對應的量化指標"""
    h, w = frame_bgr.shape[:2]
    face_mask, bbox = detect_face_bbox_and_mask(frame_bgr, model_path)
    fg_mask = build_foreground_mask(frame_bgr, bbox)

    b, g, r = cv2.split(frame_bgr.astype(np.float32))
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 計算核心指標數值
    rg = r - g
    yb = 0.5 * (r + g) - b
    c_color = np.sqrt(np.var(rg) + np.var(yb)) + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)

    face_pixels_y = gray[face_mask > 0]
    sigma_face = (np.std(face_pixels_y) / 255.0) if len(face_pixels_y) > 0 else 0.0

    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    warmth_map = cr - cb
    w_skin = float(np.mean(warmth_map[face_mask > 0])) if np.any(face_mask > 0) else 0.0

    y_fg = float(np.mean(gray[fg_mask > 0])) if np.any(fg_mask > 0) else 0.0
    y_bg = float(np.mean(gray[fg_mask == 0])) if np.any(fg_mask == 0) else 0.0
    c_fg = abs(y_fg - y_bg) / (y_fg + y_bg + 1e-5)

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    s_sharp = float(np.clip(np.var(lap) / 500.0, 0.0, 2.0))

    # --- Panel 1: Original + Spatial ROI Masks (Face & Foreground-Background) ---
    p1 = frame_bgr.copy()
    # 背景微暗處理以突顯前景分離
    bg_overlay = p1.copy()
    bg_overlay[fg_mask == 0] = (bg_overlay[fg_mask == 0] * 0.45).astype(np.uint8)
    p1 = bg_overlay
    # 繪製前景人物輪廓線 (青色)
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(p1, contours, -1, (255, 220, 0), 2, cv2.LINE_AA)
    # 繪製人臉邊界框與遮罩輪廓 (亮綠色)
    face_contours, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(p1, face_contours, -1, (0, 255, 100), 2, cv2.LINE_AA)
    fx1, fy1, fx2, fy2 = bbox
    cv2.rectangle(p1, (fx1, fy1), (fx2, fy2), (0, 255, 100), 2)
    p1_rgb = cv2.cvtColor(p1, cv2.COLOR_BGR2RGB)

    # --- Panel 2: Skin Warmth Heatmap (Cr - Cb over Facial ROI) ---
    # 將 Cr - Cb 正規化至 [0, 255] 套用 INFERNO/TURBO 暖色熱力圖，背景轉為暗灰階
    gray_3ch = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    gray_3ch = (gray_3ch * 0.35).astype(np.uint8)
    w_norm = np.clip((warmth_map - (-10.0)) / (60.0 - (-10.0)) * 255.0, 0, 255).astype(np.uint8)
    w_heat = cv2.applyColorMap(w_norm, cv2.COLORMAP_TURBO)
    p2 = gray_3ch.copy()
    p2[face_mask > 0] = cv2.addWeighted(frame_bgr, 0.25, w_heat, 0.75, 0)[face_mask > 0]
    cv2.drawContours(p2, face_contours, -1, (255, 255, 255), 1, cv2.LINE_AA)
    p2_rgb = cv2.cvtColor(p2, cv2.COLOR_BGR2RGB)

    # --- Panel 3: Facial Luminance & RMS Contrast (Shadow/Highlight Map) ---
    p3 = gray_3ch.copy()
    if np.any(face_mask > 0):
        mean_y = np.mean(face_pixels_y)
        # 計算與臉部平均亮度的偏差（正為高光、負為陰影）
        diff_y = gray - mean_y
        diff_norm = np.clip((diff_y + 60.0) / 120.0 * 255.0, 0, 255).astype(np.uint8)
        contrast_heat = cv2.applyColorMap(diff_norm, cv2.COLORMAP_COOLWARM if hasattr(cv2, "COLORMAP_COOLWARM") else cv2.COLORMAP_JET)
        p3[face_mask > 0] = contrast_heat[face_mask > 0]
    cv2.drawContours(p3, face_contours, -1, (255, 255, 255), 1, cv2.LINE_AA)
    p3_rgb = cv2.cvtColor(p3, cv2.COLOR_BGR2RGB)

    # --- Panel 4: Opponent Colorfulness & Edge Sharpness Map ---
    opp_mag = np.sqrt(rg ** 2 + yb ** 2)
    opp_norm = np.clip(opp_mag / 140.0 * 255.0, 0, 255).astype(np.uint8)
    p4 = cv2.applyColorMap(opp_norm, cv2.COLORMAP_VIRIDIS)
    # 疊加高頻銳利邊緣 (Laplacian 強邊緣)
    edges = np.abs(lap) > np.percentile(np.abs(lap), 88)
    p4[edges] = [255, 255, 255]
    p4_rgb = cv2.cvtColor(p4, cv2.COLOR_BGR2RGB)

    metrics = {
        "W_skin": w_skin,
        "sigma_face": sigma_face,
        "C_fg": c_fg,
        "C_color": c_color,
        "S_sharp": s_sharp,
    }
    return (p1_rgb, p2_rgb, p3_rgb, p4_rgb), metrics


def render_2x2_figure(panels, metrics, output_path, sec_label):
    """使用 Matplotlib 排版輸出高解析度 2x2 學術簡報圖"""
    p1_rgb, p2_rgb, p3_rgb, p4_rgb = panels

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 13.5), dpi=220)
    fig.patch.set_facecolor("#0f172a")

    titles = [
        f"(a) Spatial Segmentation Masks\nFg-Bg Contrast $C_{{fg}} = {metrics['C_fg']:.3f}$",
        f"(b) Skin Complexion Warmth ($Cr - Cb$)\nMean Facial Warmth $W_{{skin}} = {metrics['W_skin']:.2f}$",
        f"(c) Facial Luminance & Shadow Contrast\nFacial RMS Contrast $\\sigma_{{face}} = {metrics['sigma_face']:.3f}$",
        f"(d) Opponent Color & Laplacian Edges\nColorfulness $C_{{color}} = {metrics['C_color']:.1f}$ | Sharpness $S_{{sharp}} = {metrics['S_sharp']:.2f}$",
    ]

    imgs = [p1_rgb, p2_rgb, p3_rgb, p4_rgb]

    for ax, img, title in zip(axes.flat, imgs, titles):
        ax.imshow(img)
        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
            spine.set_linewidth(1.5)

    fig.suptitle(
        f"Macroscopic Visual Scene Decomposition (Sampled at {sec_label})",
        color="#38bdf8",
        fontsize=14.5,
        fontweight="bold",
        y=0.975,
    )

    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.945], h_pad=2.2, w_pad=1.5)
    plt.savefig(output_path, facecolor=fig.get_facecolor(), dpi=220)
    plt.close(fig)
    print(f"成功輸出 2x2 Macro Visual 展示圖：{output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="生成 Macroscopic Visual 2x2 空間遮罩與光影通道分解展示圖"
    )
    parser.add_argument("video_path", type=str, help="輸入的 MP4 影片路徑")
    parser.add_argument(
        "--sec",
        type=float,
        default=2.0,
        help="要截取的影片秒數（預設第 2.0 秒，避開開場黑屏）",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="macro_visual_decomposition.png",
        help="輸出的 PNG 圖檔路徑",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="face_landmarker.task 模型路徑",
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        print(f"錯誤：無法開啟影片 {args.video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frame = min(max(0, int(round(args.sec * fps))), max(0, total_frames - 1))

    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("錯誤：無法讀取指定秒數的影格。")
        sys.exit(1)

    panels, metrics = compute_macro_visual_panels(frame, args.model)
    render_2x2_figure(panels, metrics, args.out, f"t = {args.sec:.1f}s")


if __name__ == "__main__":
    main()
