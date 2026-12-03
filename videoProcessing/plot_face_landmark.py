import argparse
import os
import sys
import time
from pathlib import Path
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 確保無論從專案根目錄或 videoProcessing 子目錄執行都能找到 config
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from config import MODEL_FILE_NAME as CONFIG_MODEL_FILE_NAME

# 預設模型下載連結與檔名
MODEL_FILE_NAME = str(CONFIG_MODEL_FILE_NAME)
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

# 取得 MediaPipe 標準 468 點臉部三角網格拓撲 (FACEMESH_TESSELATION)
try:
    FACEMESH_TESSELATION = vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    HAS_NATIVE_TESSELATION = True
except AttributeError:
    try:
        FACEMESH_TESSELATION = mp.solutions.face_mesh.FACEMESH_TESSELATION
        HAS_NATIVE_TESSELATION = True
    except AttributeError:
        FACEMESH_TESSELATION = None
        HAS_NATIVE_TESSELATION = False


def ensure_model_exists(model_path):
    """若本機不存在模型檔，則自動下載"""
    if not os.path.exists(model_path):
        print(f"找不到模型檔案 {model_path}，正在自 Google 下載...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print("模型下載完成！")


def process_video_landmarks(video_path, model_path=MODEL_FILE_NAME):
    ensure_model_exists(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"錯誤：無法開啟影片檔案 {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = int(total_frames / fps) if fps > 0 else 0

    print("影片載入成功:")
    print(f" - FPS: {fps:.2f}")
    print(f" - 總幀數: {total_frames}")
    print(f" - 預估時長: {duration_sec} 秒")
    print("正在初始化 MediaPipe FaceLandmarker (Tasks API)...")

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    extracted_data = []

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        current_sec = 0
        while True:
            target_frame_idx = int(round(current_sec * fps))
            if target_frame_idx >= total_frames:
                break

            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=rgb_frame
            )

            detection_result = landmarker.detect(mp_image)

            face_landmarks = None
            if detection_result.face_landmarks:
                face_landmarks = detection_result.face_landmarks[0]

            extracted_data.append(
                {
                    "sec": current_sec,
                    "frame_idx": target_frame_idx,
                    "image": frame,
                    "landmarks": face_landmarks,
                }
            )

            current_sec += 1

    cap.release()
    print(f"提取完成！共提取 {len(extracted_data)} 個關鍵秒數幀。")
    return extracted_data


def draw_point_cloud(image, landmarks):
    """模式 0: 繪製 478 點 3D Point Cloud（綠色面部點 + 紅色虹膜點）"""
    h, w, _ = image.shape
    for idx, lm in enumerate(landmarks):
        px, py = int(lm.x * w), int(lm.y * h)
        if idx >= 468:
            cv2.circle(image, (px, py), 2, (0, 0, 255), -1)  # 紅色標示虹膜
        else:
            cv2.circle(image, (px, py), 1, (0, 255, 0), -1)  # 綠色標示面部特徵點


def draw_triangular_mesh(image, landmarks):
    """模式 1: 繪製 468 點臉部 Triangular Mesh（三角網格線 + 頂點）"""
    h, w, _ = image.shape
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    overlay = image.copy()

    if HAS_NATIVE_TESSELATION and FACEMESH_TESSELATION is not None:
        for conn in FACEMESH_TESSELATION:
            start_idx = conn.start if hasattr(conn, "start") else conn[0]
            end_idx = conn.end if hasattr(conn, "end") else conn[1]
            if start_idx < len(pts) and end_idx < len(pts):
                cv2.line(overlay, pts[start_idx], pts[end_idx], (255, 220, 0), 1, cv2.LINE_AA)
    else:
        face_pts = pts[:468]
        xs = [p[0] for p in face_pts]
        ys = [p[1] for p in face_pts]
        rect = (max(0, min(xs) - 10), max(0, min(ys) - 10),
                min(w, max(xs) + 10) - max(0, min(xs) - 10),
                min(h, max(ys) + 10) - max(0, min(ys) - 10))
        subdiv = cv2.Subdiv2D(rect)
        for p in face_pts:
            if rect[0] <= p[0] < rect[0] + rect[2] and rect[1] <= p[1] < rect[1] + rect[3]:
                subdiv.insert(p)
        for t in subdiv.getTriangleList():
            pt1 = (int(t[0]), int(t[1]))
            pt2 = (int(t[2]), int(t[3]))
            pt3 = (int(t[4]), int(t[5]))
            cv2.line(overlay, pt1, pt2, (255, 220, 0), 1, cv2.LINE_AA)
            cv2.line(overlay, pt2, pt3, (255, 220, 0), 1, cv2.LINE_AA)
            cv2.line(overlay, pt3, pt1, (255, 220, 0), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.65, image, 0.35, 0, image)

    for idx, (px, py) in enumerate(pts):
        if idx >= 468:
            cv2.circle(image, (px, py), 2, (0, 0, 255), -1)
        else:
            cv2.circle(image, (px, py), 1, (0, 255, 180), -1)


def compose_aspect_preserved_canvas(frame, win_w, win_h, is_playing, display_mode):
    """
    將原始影像等比例縮放（Letterbox / Pillarbox 置中黑邊）至目前視窗大小，
    並在視窗最下方固定繪製固定高度的 UI 控制列，確保無論視窗如何放大或拉寬都不會變形。
    """
    bar_height = 56
    win_w = max(320, int(win_w))
    win_h = max(bar_height + 160, int(win_h))

    avail_h = win_h - bar_height
    src_h, src_w = frame.shape[:2]

    # 計算等比例縮放倍率
    scale = min(win_w / src_w, avail_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_frame = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    # 建立深色背景畫布並置中貼上等比例影片
    canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    canvas[:] = (15, 18, 24)
    offset_x = (win_w - new_w) // 2
    offset_y = (avail_h - new_h) // 2
    canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized_frame

    # 繪製底部固定高度控制列
    bar_y1 = win_h - bar_height
    bar_y2 = win_h
    cv2.rectangle(canvas, (0, bar_y1), (win_w, bar_y2), (24, 28, 38), -1)
    cv2.line(canvas, (0, bar_y1), (win_w, bar_y1), (75, 85, 105), 1)

    pad = 12
    btn_h = bar_height - 16
    btn_y1 = bar_y1 + 8
    btn_y2 = btn_y1 + btn_h

    # 1. 播放 / 暫停按鈕 (限制最大寬度避免全螢幕時過寬)
    play_w = min(220, max(110, int((win_w - pad * 3) * 0.35)))
    play_rect = (pad, btn_y1, pad + play_w, btn_y2)
    play_bg = (40, 140, 60) if not is_playing else (30, 120, 210)
    cv2.rectangle(canvas, (play_rect[0], play_rect[1]), (play_rect[2], play_rect[3]), play_bg, -1)
    cv2.rectangle(canvas, (play_rect[0], play_rect[1]), (play_rect[2], play_rect[3]), (220, 230, 240), 1)

    cx = play_rect[0] + 22
    cy = (btn_y1 + btn_y2) // 2
    if not is_playing:
        tri = np.array([[cx - 6, cy - 8], [cx - 6, cy + 8], [cx + 8, cy]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri], (255, 255, 255))
        play_label = "PLAY"
    else:
        cv2.rectangle(canvas, (cx - 6, cy - 8), (cx - 2, cy + 8), (255, 255, 255), -1)
        cv2.rectangle(canvas, (cx + 2, cy - 8), (cx + 6, cy + 8), (255, 255, 255), -1)
        play_label = "PAUSE"

    cv2.putText(
        canvas,
        play_label,
        (cx + 16, cy + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # 2. 顯示模式切換按鈕
    mode_x1 = play_rect[2] + pad
    mode_x2 = min(win_w - pad, mode_x1 + 320) if win_w > 640 else (win_w - pad)
    mode_rect = (mode_x1, btn_y1, mode_x2, btn_y2)
    mode_bg = (130, 90, 30) if display_mode == 1 else (55, 70, 95)
    cv2.rectangle(canvas, (mode_rect[0], mode_rect[1]), (mode_rect[2], mode_rect[3]), mode_bg, -1)
    cv2.rectangle(canvas, (mode_rect[0], mode_rect[1]), (mode_rect[2], mode_rect[3]), (220, 230, 240), 1)

    mode_label = "Mode: Point Cloud" if display_mode == 0 else "Mode: Tri Mesh"
    text_size, _ = cv2.getTextSize(mode_label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    tx = mode_x1 + max(8, ((mode_x2 - mode_x1) - text_size[0]) // 2)
    cv2.putText(
        canvas,
        mode_label,
        (tx, cy + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return canvas, play_rect, mode_rect


def interactive_viewer(extracted_data):
    if not extracted_data:
        print("沒有提取到任何有效幀。")
        return

    window_name = "MediaPipe FaceLandmarker Viewer (Press 'q' to exit)"
    # WINDOW_FREERATIO 防止 OpenCV 底層強制拉伸緩衝區，由我們手動進行等比例縮放
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)

    src_h, src_w = extracted_data[0]["image"].shape[:2]
    init_h = 820
    init_w = max(420, int(round((init_h - 56) * (src_w / src_h))))
    cv2.resizeWindow(window_name, init_w, init_h)

    total_steps = len(extracted_data)
    state = {
        "current_idx": 0,
        "display_mode": 0,   # 0: Point Cloud, 1: Triangular Mesh
        "is_playing": False,
        "last_play_time": time.time(),
        "play_rect": (0, 0, 0, 0),
        "mode_rect": (0, 0, 0, 0),
    }

    def on_sec_trackbar(val):
        state["current_idx"] = val

    def on_mode_trackbar(val):
        state["display_mode"] = val

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            px1, py1, px2, py2 = state["play_rect"]
            mx1, my1, mx2, my2 = state["mode_rect"]
            if px1 <= x <= px2 and py1 <= y <= py2:
                state["is_playing"] = not state["is_playing"]
                state["last_play_time"] = time.time()
            elif mx1 <= x <= mx2 and my1 <= y <= my2:
                state["display_mode"] = 1 - state["display_mode"]
                cv2.setTrackbarPos("Mesh(0:Pt/1:Tri)", window_name, state["display_mode"])

    cv2.createTrackbar("Sec", window_name, 0, total_steps - 1, on_sec_trackbar)
    cv2.createTrackbar("Mesh(0:Pt/1:Tri)", window_name, 0, 1, on_mode_trackbar)
    cv2.setMouseCallback(window_name, on_mouse)

    print("\n--- 操作說明 ---")
    print(" [滑鼠點擊]  ：點擊畫面下方 [PLAY/PAUSE] 播放鍵，或 [Mode] 切換 Point Cloud / Triangular Mesh")
    print(" [Space]     ：播放 / 暫停")
    print(" [M]         ：切換 Point Cloud / Triangular Mesh")
    print(" [A] 或 [<-] ：上一秒（自動暫停）")
    print(" [D] 或 [->] ：下一秒（自動暫停）")
    print(" [Q] 或 [ESC]：離開視窗")

    while True:
        # 檢查視窗是否已被使用者按右上角 X 關閉
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

        # 自動播放計時器（每秒推進 1 個關鍵秒數幀）
        if state["is_playing"]:
            now = time.time()
            if now - state["last_play_time"] >= 1.0:
                state["last_play_time"] = now
                if state["current_idx"] < total_steps - 1:
                    state["current_idx"] += 1
                    cv2.setTrackbarPos("Sec", window_name, state["current_idx"])
                else:
                    state["is_playing"] = False

        idx = state["current_idx"]
        data = extracted_data[idx]
        annotated_frame = data["image"].copy()

        if data["landmarks"]:
            if state["display_mode"] == 0:
                draw_point_cloud(annotated_frame, data["landmarks"])
                mode_str = "Point Cloud"
            else:
                draw_triangular_mesh(annotated_frame, data["landmarks"])
                mode_str = "Triangular Mesh"
            status_text = f"Face Detected (478 pts | {mode_str})"
            status_color = (0, 255, 0)
        else:
            status_text = "No Face Detected"
            status_color = (0, 0, 255)

        info_text = f"Time: {data['sec']}s / {total_steps-1}s (Frame #{data['frame_idx']}) - {status_text}"
        cv2.putText(
            annotated_frame,
            info_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            status_color,
            2,
            cv2.LINE_AA,
        )

        # 取得目前視窗實際像素尺寸，並進行等比例縮放合成（防止視窗放大或最大化時拉扁變形）
        try:
            _, _, win_w, win_h = cv2.getWindowImageRect(window_name)
        except cv2.error:
            win_w, win_h = init_w, init_h

        if win_w <= 0 or win_h <= 0:
            win_w, win_h = init_w, init_h

        canvas, play_rect, mode_rect = compose_aspect_preserved_canvas(
            annotated_frame, win_w, win_h, state["is_playing"], state["display_mode"]
        )
        state["play_rect"] = play_rect
        state["mode_rect"] = mode_rect

        cv2.imshow(window_name, canvas)

        key = cv2.waitKey(30) & 0xFF
        if key in [ord("q"), ord("Q"), 27]:
            break
        elif key == 32:  # Space 鍵切換播放/暫停
            state["is_playing"] = not state["is_playing"]
            state["last_play_time"] = time.time()
        elif key in [ord("m"), ord("M")]:  # M 鍵切換 Point Cloud / Triangular Mesh
            state["display_mode"] = 1 - state["display_mode"]
            cv2.setTrackbarPos("Mesh(0:Pt/1:Tri)", window_name, state["display_mode"])
        elif key in [ord("a"), ord("A"), 81]:
            state["is_playing"] = False
            if state["current_idx"] > 0:
                state["current_idx"] -= 1
                cv2.setTrackbarPos("Sec", window_name, state["current_idx"])
        elif key in [ord("d"), ord("D"), 83]:
            state["is_playing"] = False
            if state["current_idx"] < total_steps - 1:
                state["current_idx"] += 1
                cv2.setTrackbarPos("Sec", window_name, state["current_idx"])

        if cv2.getTrackbarPos("Sec", window_name) != state["current_idx"]:
            cv2.setTrackbarPos("Sec", window_name, state["current_idx"])
        if cv2.getTrackbarPos("Mesh(0:Pt/1:Tri)", window_name) != state["display_mode"]:
            cv2.setTrackbarPos("Mesh(0:Pt/1:Tri)", window_name, state["display_mode"])

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="使用新版 MediaPipe Face Landmarker (Tasks API) 提取影片關鍵幀特徵點"
    )
    parser.add_argument("video_path", type=str, help="輸入的 MP4 影片路徑")
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_FILE_NAME,
        help="face_landmarker.task 模型路徑",
    )
    args = parser.parse_args()

    results = process_video_landmarks(args.video_path, args.model)
    interactive_viewer(results)
