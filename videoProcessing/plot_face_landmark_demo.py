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


def process_video_full_fps(video_path, model_path=MODEL_FILE_NAME):
    """全幀率逐幀提取 478 點人臉特徵點（用於流暢示範影片播放）"""
    ensure_model_exists(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"錯誤：無法開啟影片檔案 {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0

    print("影片載入成功:")
    print(f" - FPS: {fps:.2f}")
    print(f" - 總幀數: {total_frames}")
    print(f" - 預估時長: {duration_sec:.1f} 秒")
    print("正在使用 MediaPipe FaceLandmarker (VIDEO Mode) 逐幀提取人臉特徵點...")

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    extracted_frames = []
    frame_idx = 0

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(round((frame_idx / fps) * 1000))

            detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

            face_landmarks = None
            if detection_result.face_landmarks:
                face_landmarks = detection_result.face_landmarks[0]

            extracted_frames.append(
                {
                    "frame_idx": frame_idx,
                    "sec": frame_idx / fps,
                    "image": frame,
                    "landmarks": face_landmarks,
                }
            )

            frame_idx += 1
            if frame_idx % 60 == 0 or frame_idx == total_frames:
                pct = (frame_idx / max(1, total_frames)) * 100
                print(f"\r預處理進度: {frame_idx}/{total_frames} 幀 ({pct:.1f}%)", end="", flush=True)

    cap.release()
    print(f"\n提取完成！共載入 {len(extracted_frames)} 幀（{fps:.2f} FPS）。")
    return extracted_frames, fps


def draw_point_cloud(image, landmarks):
    """模式 0: 繪製 478 點 3D Point Cloud（綠色面部點 + 紅色虹膜點）"""
    h, w, _ = image.shape
    for idx, lm in enumerate(landmarks):
        px, py = int(lm.x * w), int(lm.y * h)
        if idx >= 468:
            cv2.circle(image, (px, py), 2, (0, 0, 255), -1)
        else:
            cv2.circle(image, (px, py), 1, (0, 255, 0), -1)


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
        rect = (
            max(0, min(xs) - 10),
            max(0, min(ys) - 10),
            min(w, max(xs) + 10) - max(0, min(xs) - 10),
            min(h, max(ys) + 10) - max(0, min(ys) - 10),
        )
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


def draw_panel_badge(img, text, bg_color=(20, 24, 34), border_color=(90, 105, 130)):
    """在左右畫面左上角繪製半透明標題標籤"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x1, y1 = 16, 16
    x2, y2 = x1 + tw + 20, y1 + th + 16
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), border_color, 1)
    cv2.putText(img, text, (x1 + 10, y1 + th + 8), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def compose_split_demo_canvas(
    left_frame,
    right_frame,
    win_w,
    win_h,
    is_playing,
    display_mode,
    show_controls=True,
    time_label="",
):
    """
    左右並排合成示範畫面（左：原始影片，右：人臉特徵追蹤），
    無論視窗如何放大或拉寬，左右雙畫面永遠保持原始長闊比置中顯示。
    """
    bar_height = 56 if show_controls else 0
    win_w = max(480, int(win_w))
    win_h = max(bar_height + 200, int(win_h))

    avail_h = win_h - bar_height
    gap = 6  # 左右畫面中間分隔線寬度
    half_w = (win_w - gap) // 2

    src_h, src_w = left_frame.shape[:2]
    scale = min(half_w / src_w, avail_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    left_resized = cv2.resize(left_frame, (new_w, new_h), interpolation=interp)
    right_resized = cv2.resize(right_frame, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    canvas[:] = (14, 17, 23)

    # 左半邊置中貼上原始影片
    left_x = (half_w - new_w) // 2
    offset_y = (avail_h - new_h) // 2
    canvas[offset_y:offset_y + new_h, left_x:left_x + new_w] = left_resized

    # 中間分隔線
    div_x = half_w + gap // 2
    cv2.line(canvas, (div_x, 0), (div_x, avail_h), (65, 75, 95), 2)

    # 右半邊置中貼上人臉追蹤影片
    right_x = half_w + gap + (half_w - new_w) // 2
    canvas[offset_y:offset_y + new_h, right_x:right_x + new_w] = right_resized

    play_rect = (0, 0, 0, 0)
    mode_rect = (0, 0, 0, 0)

    if show_controls:
        bar_y1 = win_h - bar_height
        bar_y2 = win_h
        cv2.rectangle(canvas, (0, bar_y1), (win_w, bar_y2), (24, 28, 38), -1)
        cv2.line(canvas, (0, bar_y1), (win_w, bar_y1), (75, 85, 105), 1)

        pad = 12
        btn_h = bar_height - 16
        btn_y1 = bar_y1 + 8
        btn_y2 = btn_y1 + btn_h

        # 1. Play / Pause 按鈕
        play_w = min(190, max(110, int(win_w * 0.18)))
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
            canvas, play_label, (cx + 16, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
        )

        # 2. Point Cloud / Triangular Mesh 切換按鈕
        mode_x1 = play_rect[2] + pad
        mode_w = min(260, max(170, int(win_w * 0.25)))
        mode_x2 = mode_x1 + mode_w
        mode_rect = (mode_x1, btn_y1, mode_x2, btn_y2)
        mode_bg = (130, 90, 30) if display_mode == 1 else (55, 70, 95)
        cv2.rectangle(canvas, (mode_rect[0], mode_rect[1]), (mode_rect[2], mode_rect[3]), mode_bg, -1)
        cv2.rectangle(canvas, (mode_rect[0], mode_rect[1]), (mode_rect[2], mode_rect[3]), (220, 230, 240), 1)

        mode_label = "Mode: Point Cloud" if display_mode == 0 else "Mode: Tri Mesh"
        text_size, _ = cv2.getTextSize(mode_label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        tx = mode_x1 + max(8, ((mode_x2 - mode_x1) - text_size[0]) // 2)
        cv2.putText(
            canvas, mode_label, (tx, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA
        )

        # 3. 右側時間與錄影提示資訊
        if time_label:
            t_size, _ = cv2.getTextSize(time_label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            tx_info = win_w - pad - t_size[0]
            if tx_info > mode_x2 + 12:
                cv2.putText(
                    canvas, time_label, (tx_info, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 210, 225), 1, cv2.LINE_AA
                )

    return canvas, play_rect, mode_rect


def run_split_demo_viewer(extracted_frames, fps):
    if not extracted_frames:
        print("沒有提取到任何有效幀。")
        return

    window_name = "Videolytics-Health Demo: Original vs. Face Mesh (Press 'q' to exit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)

    src_h, src_w = extracted_frames[0]["image"].shape[:2]
    init_h = 780
    init_w = max(720, int(round((init_h - 56) * (src_w / src_h) * 2)) + 6)
    cv2.resizeWindow(window_name, init_w, init_h)

    total_frames = len(extracted_frames)
    frame_interval = 1.0 / fps

    state = {
        "current_idx": 0,
        "display_mode": 1,   # 預設使用 1: Triangular Mesh（示範效果最直觀，可隨時切回 0: Point Cloud）
        "is_playing": True,  # 啟動後自動流暢播放
        "show_controls": True,
        "play_start_wall": time.perf_counter(),
        "play_start_frame": 0,
        "play_rect": (0, 0, 0, 0),
        "mode_rect": (0, 0, 0, 0),
    }

    def sync_play_anchor():
        state["play_start_wall"] = time.perf_counter()
        state["play_start_frame"] = state["current_idx"]

    def on_frame_trackbar(val):
        if val != state["current_idx"]:
            state["current_idx"] = val
            sync_play_anchor()

    def on_mode_trackbar(val):
        state["display_mode"] = val

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and state["show_controls"]:
            px1, py1, px2, py2 = state["play_rect"]
            mx1, my1, mx2, my2 = state["mode_rect"]
            if px1 <= x <= px2 and py1 <= y <= py2:
                state["is_playing"] = not state["is_playing"]
                sync_play_anchor()
            elif mx1 <= x <= mx2 and my1 <= y <= my2:
                state["display_mode"] = 1 - state["display_mode"]
                cv2.setTrackbarPos("Mesh(0:Pt/1:Tri)", window_name, state["display_mode"])

    cv2.createTrackbar("Frame", window_name, 0, total_frames - 1, on_frame_trackbar)
    cv2.createTrackbar("Mesh(0:Pt/1:Tri)", window_name, state["display_mode"], 1, on_mode_trackbar)
    cv2.setMouseCallback(window_name, on_mouse)

    print("\n--- 示範模式操作說明 ---")
    print(" [滑鼠點擊]  ：點擊底部 [PLAY/PAUSE] 播放鍵，或 [Mode] 切換 Point Cloud / Triangular Mesh")
    print(" [Space]     ：播放 / 暫停")
    print(" [M]         ：切換 Point Cloud (478 pts) / Triangular Mesh (468 pts)")
    print(" [H]         ：隱藏 / 顯示底部按鈕列（適合錄製乾淨 Demo 畫面）")
    print(" [A] 或 [<-] ：上一幀（自動暫停）")
    print(" [D] 或 [->] ：下一幀（自動暫停）")
    print(" [R]         ：從頭播放")
    print(" [Q] 或 [ESC]：離開視窗")

    while True:
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

        # 精準按原始影片 FPS 推進幀數（不掉速、不跳秒）
        if state["is_playing"]:
            elapsed = time.perf_counter() - state["play_start_wall"]
            target_idx = state["play_start_frame"] + int(elapsed / frame_interval)
            if target_idx < total_frames:
                if target_idx != state["current_idx"]:
                    state["current_idx"] = target_idx
                    cv2.setTrackbarPos("Frame", window_name, state["current_idx"])
            else:
                state["current_idx"] = total_frames - 1
                cv2.setTrackbarPos("Frame", window_name, state["current_idx"])
                state["is_playing"] = False

        idx = state["current_idx"]
        data = extracted_frames[idx]

        # 左側：完整原始影片
        left_frame = data["image"].copy()
        draw_panel_badge(left_frame, "Original Video", bg_color=(20, 24, 34), border_color=(100, 115, 140))

        # 右側：即時提取臉部特徵點 / 三角網格影片
        right_frame = data["image"].copy()
        if data["landmarks"]:
            if state["display_mode"] == 0:
                draw_point_cloud(right_frame, data["landmarks"])
                badge_text = "Face Capture: Point Cloud (478 pts)"
            else:
                draw_triangular_mesh(right_frame, data["landmarks"])
                badge_text = "Face Capture: Triangular Mesh (468 pts)"
            draw_panel_badge(right_frame, badge_text, bg_color=(15, 55, 45), border_color=(0, 220, 140))
        else:
            draw_panel_badge(right_frame, "Face Capture: Searching...", bg_color=(65, 20, 25), border_color=(0, 80, 255))

        try:
            _, _, win_w, win_h = cv2.getWindowImageRect(window_name)
        except cv2.error:
            win_w, win_h = init_w, init_h
        if win_w <= 0 or win_h <= 0:
            win_w, win_h = init_w, init_h

        total_sec = (total_frames - 1) / fps
        time_label = f"{data['sec']:.1f}s / {total_sec:.1f}s  |  Frame {idx + 1}/{total_frames}  [H: Hide UI]"

        canvas, play_rect, mode_rect = compose_split_demo_canvas(
            left_frame=left_frame,
            right_frame=right_frame,
            win_w=win_w,
            win_h=win_h,
            is_playing=state["is_playing"],
            display_mode=state["display_mode"],
            show_controls=state["show_controls"],
            time_label=time_label,
        )
        state["play_rect"] = play_rect
        state["mode_rect"] = mode_rect

        cv2.imshow(window_name, canvas)

        key = cv2.waitKey(10) & 0xFF
        if key in [ord("q"), ord("Q"), 27]:
            break
        elif key == 32:  # Space: Play / Pause
            if not state["is_playing"] and state["current_idx"] >= total_frames - 1:
                state["current_idx"] = 0
                cv2.setTrackbarPos("Frame", window_name, 0)
            state["is_playing"] = not state["is_playing"]
            sync_play_anchor()
        elif key in [ord("m"), ord("M")]:  # M: Toggle Point Cloud / Triangular Mesh
            state["display_mode"] = 1 - state["display_mode"]
            cv2.setTrackbarPos("Mesh(0:Pt/1:Tri)", window_name, state["display_mode"])
        elif key in [ord("h"), ord("H")]:  # H: Hide / Show bottom control bar
            state["show_controls"] = not state["show_controls"]
        elif key in [ord("r"), ord("R")]:  # R: Restart from frame 0
            state["current_idx"] = 0
            state["is_playing"] = True
            cv2.setTrackbarPos("Frame", window_name, 0)
            sync_play_anchor()
        elif key in [ord("a"), ord("A"), 81]:
            state["is_playing"] = False
            if state["current_idx"] > 0:
                state["current_idx"] -= 1
                cv2.setTrackbarPos("Frame", window_name, state["current_idx"])
        elif key in [ord("d"), ord("D"), 83]:
            state["is_playing"] = False
            if state["current_idx"] < total_frames - 1:
                state["current_idx"] += 1
                cv2.setTrackbarPos("Frame", window_name, state["current_idx"])

        if cv2.getTrackbarPos("Mesh(0:Pt/1:Tri)", window_name) != state["display_mode"]:
            cv2.setTrackbarPos("Mesh(0:Pt/1:Tri)", window_name, state["display_mode"])

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="全幀率左右並排人臉特徵追蹤示範工具 (Original vs. Face Mesh)"
    )
    parser.add_argument("video_path", type=str, help="輸入的 MP4 影片路徑")
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_FILE_NAME,
        help="face_landmarker.task 模型路徑",
    )
    args = parser.parse_args()

    frames, video_fps = process_video_full_fps(args.video_path, args.model)
    run_split_demo_viewer(frames, video_fps)
