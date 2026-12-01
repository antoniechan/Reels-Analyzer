import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, stft

# 確保無論從專案根目錄或 videoProcessing 子目錄執行都能找到 config
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))


def extract_audio_16k_mono(input_path):
    """使用 ffmpeg 將影片或音訊轉為 16kHz 單聲道 WAV 並讀取波形"""
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_wav_path = tmp_wav.name
    tmp_wav.close()

    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            tmp_wav_path,
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        sr, data = wavfile.read(tmp_wav_path)
        audio = data.astype(np.float32) / 32768.0
        return sr, audio
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"錯誤：無法透過 ffmpeg 提取音訊（請確認系統已安裝 ffmpeg）：{exc}")
        sys.exit(1)
    finally:
        if os.path.exists(tmp_wav_path):
            os.remove(tmp_wav_path)


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(sr, n_fft, n_mels=64, fmin=50.0, fmax=8000.0):
    """建立 64-bin Mel 濾波器組（對應論文 64-bin Log-Mel Spectrogram）"""
    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(f_left, f_center):
            if f_center > f_left:
                fbank[m - 1, k] = (k - f_left) / (f_center - f_left)
        for k in range(f_center, f_right):
            if f_right > f_center:
                fbank[m - 1, k] = (f_right - k) / (f_right - f_center)
    return fbank


def compute_acoustic_features(sr, audio, max_sec=60.0):
    """計算逐秒人聲能量門控、64-bin Log-Mel Spectrogram、語音突顯脈衝與語速離散度"""
    max_samples = int(max_sec * sr)
    if len(audio) > max_samples:
        audio = audio[:max_samples]

    total_sec = int(np.floor(len(audio) / sr))
    if total_sec < 2:
        print("錯誤：音訊長度過短（不足 2 秒）。")
        sys.exit(1)

    audio = audio[: total_sec * sr]
    t_wave = np.arange(len(audio)) / sr

    # 1. 64-bin Log-Mel Spectrogram (25ms Hann window = 400 samples, 10ms hop = 160 samples)
    n_fft = 512
    win_len = int(0.025 * sr)
    hop_len = int(0.010 * sr)
    f_stft, t_stft, Zxx = stft(
        audio, fs=sr, window="hann", nperseg=win_len, noverlap=win_len - hop_len, nfft=n_fft
    )
    power_spec = np.abs(Zxx) ** 2
    mel_fb = build_mel_filterbank(sr, n_fft, n_mels=64, fmin=50.0, fmax=sr / 2.0)
    mel_spec = np.dot(mel_fb, power_spec)
    log_mel = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))

    # 2. 核心人聲頻段濾波 (300 - 3400 Hz Vocal-Band Gating)
    sos_vocal = butter(4, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    vocal_audio = sosfilt(sos_vocal, audio)

    # 3. 逐秒計算歸一化人聲能量 E_core(t) 與局部屋頂突顯脈衝 P_sal(t)
    sec_grid = np.arange(total_sec)
    e_core_raw = np.zeros(total_sec, dtype=np.float32)
    f0_excursion = np.zeros(total_sec, dtype=np.float32)

    # 利用頻譜質心變化近似音調起伏 |\Delta F_0(t)| / \bar{F}_0
    vocal_mask = (f_stft >= 85.0) & (f_stft <= 500.0)
    f_pitch_band = f_stft[vocal_mask][:, None]
    p_pitch_band = power_spec[vocal_mask, :] + 1e-10
    pitch_centroid = np.sum(f_pitch_band * p_pitch_band, axis=0) / np.sum(p_pitch_band, axis=0)
    mean_f0 = float(np.mean(pitch_centroid)) + 1e-5

    for t in range(total_sec):
        seg = vocal_audio[t * sr : (t + 1) * sr]
        e_core_raw[t] = float(np.sqrt(np.mean(seg ** 2)))

        frame_mask = (t_stft >= t) & (t_stft < t + 1)
        if np.any(frame_mask):
            c_seg = pitch_centroid[frame_mask]
            f0_excursion[t] = float(np.std(c_seg)) / mean_f0

    e_min, e_max = float(np.min(e_core_raw)), float(np.max(e_core_raw))
    e_tilde = (e_core_raw - e_min) / (e_max - e_min + 1e-8)

    mu_e = float(np.mean(e_core_raw))
    sigma_e = float(np.std(e_core_raw)) + 1e-8
    p_sal = np.maximum(0.0, (e_core_raw - mu_e) / sigma_e) * (1.0 + f0_excursion)

    e_pros_mean = float(np.mean(e_tilde))
    sigma_pros = float(np.std(e_tilde))

    # 計算門控後的頻譜視覺化 (Gated Log-Mel: 靜音雜訊段壓暗，凸顯人聲語音塊)
    gate_per_frame = np.interp(t_stft, sec_grid + 0.5, e_tilde)
    vmin, vmax = np.percentile(log_mel, 5), np.percentile(log_mel, 99.5)
    log_mel_norm = np.clip((log_mel - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
    gated_log_mel = log_mel_norm * (0.18 + 0.82 * gate_per_frame[None, :])

    return {
        "sr": sr,
        "t_wave": t_wave,
        "audio": audio,
        "t_stft": t_stft,
        "gated_log_mel": gated_log_mel,
        "sec_grid": sec_grid,
        "e_tilde": e_tilde,
        "p_sal": p_sal,
        "e_pros_mean": e_pros_mean,
        "sigma_pros": sigma_pros,
        "total_sec": total_sec,
    }


def render_acoustic_dashboard(feat, output_path, title_prefix="Audio Modality Extraction"):
    """生成 3 層式深色學術簡報圖（Waveform + Vocal Gate / Gated Log-Mel / Saliency Pulse）"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, axes = plt.subplots(
        3, 1, figsize=(13.5, 8.8), dpi=220, sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.35, 1.15]}
    )
    fig.patch.set_facecolor("#0f172a")

    total_sec = feat["total_sec"]
    sec_grid = feat["sec_grid"]
    e_tilde = feat["e_tilde"]
    p_sal = feat["p_sal"]

    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9.5)
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
            spine.set_linewidth(1.2)
        ax.grid(True, linestyle="--", alpha=0.22, color="#94a3b8")

    # --- Panel 1: Raw Waveform + Vocal-Band Energy Gating \tilde{E}_{core}(t) ---
    ax1 = axes[0]
    # 降採樣波形加速繪圖並保持銳利度
    step = max(1, len(feat["audio"]) // 12000)
    ax1.plot(feat["t_wave"][::step], feat["audio"][::step], color="#475569", linewidth=0.55, alpha=0.85, label="Raw Waveform (16 kHz)")

    ax1_twin = ax1.twinx()
    ax1_twin.step(sec_grid + 0.5, e_tilde, where="mid", color="#38bdf8", linewidth=2.0, label=r"Vocal-Band Gate $\tilde{E}_{\mathrm{core}}(t)$ (300–3400 Hz)")
    ax1_twin.fill_between(sec_grid + 0.5, 0, e_tilde, step="mid", color="#38bdf8", alpha=0.18)
    ax1_twin.set_ylim(0, 1.12)
    ax1_twin.set_ylabel("Normalized Gate", color="#38bdf8", fontsize=9.5, fontweight="bold")
    ax1_twin.tick_params(colors="#38bdf8", labelsize=9)
    ax1_twin.spines["top"].set_visible(False)
    ax1_twin.spines["left"].set_visible(False)
    ax1_twin.spines["bottom"].set_visible(False)
    ax1_twin.spines["right"].set_edgecolor("#334155")

    # 標出前 5 秒 Hook 視窗
    hook_end = min(5, total_sec)
    ax1.axvspan(0, hook_end, color="#f59e0b", alpha=0.14)
    ax1.text(0.25, 0.82 * np.max(np.abs(feat["audio"]) + 1e-4), "5s Hook Window", color="#fbbf24", fontsize=9, fontweight="bold")

    ax1.set_ylabel("Amplitude", color="#cbd5e1", fontsize=9.5, fontweight="bold")
    ax1.set_title(
        f"(a) Physical Vocal-Band Energy Gating   |   Mean Prosodic Energy $\\bar{{E}}_{{\\mathrm{{pros}}}} = {feat['e_pros_mean']:.3f}$,  Dispersion $\\sigma_{{\\mathrm{{pros}}}} = {feat['sigma_pros']:.3f}$",
        color="#f8fafc", fontsize=11, fontweight="bold", loc="left", pad=8
    )

    # --- Panel 2: Gated 64-Bin Log-Mel Spectrogram ---
    ax2 = axes[1]
    im = ax2.imshow(
        feat["gated_log_mel"],
        aspect="auto",
        origin="lower",
        extent=[0, total_sec, 0, 64],
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
    )
    ax2.axvline(hook_end, color="#fbbf24", linestyle="--", linewidth=1.3, alpha=0.85)
    ax2.set_ylabel("Mel Filter Bins (0–64)", color="#cbd5e1", fontsize=9.5, fontweight="bold")
    ax2.set_title(
        "(b) Vocal-Gated 64-Bin Log-Mel Spectrogram (Suppresses Background Noise During Intentional Pauses)",
        color="#f8fafc", fontsize=11, fontweight="bold", loc="left", pad=8
    )

    # --- Panel 3: Second-Level Acoustic Saliency Pulse P_{sal}(t) ---
    ax3 = axes[2]
    ax3.axvspan(0, hook_end, color="#f59e0b", alpha=0.12)
    bars = ax3.bar(sec_grid + 0.5, p_sal, width=0.72, color="#10b981", edgecolor="#34d399", linewidth=0.8, alpha=0.9)

    # 標出語音強調峰值 (Top 20% 脈衝)
    peak_thresh = float(np.percentile(p_sal, 80)) if np.max(p_sal) > 0 else 0.5
    for idx, val in enumerate(p_sal):
        if val >= peak_thresh and val > 0.1:
            bars[idx].set_facecolor("#f43f5e")
            bars[idx].set_edgecolor("#fda4af")

    ax3.axhline(peak_thresh, color="#fda4af", linestyle=":", linewidth=1.2, label=f"Prosodic Emphasis Peak Threshold ({peak_thresh:.2f})")
    ax3.set_ylabel(r"Saliency $P_{\mathrm{sal}}(t)$", color="#cbd5e1", fontsize=9.5, fontweight="bold")
    ax3.set_xlabel("Video Timeline (Seconds)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax3.set_title(
        "(c) Second-Level Acoustic Saliency Pulse $P_{\\mathrm{sal}}(t)$ (Vocal Energy Burst $\\times$ Pitch Excursion)",
        color="#f8fafc", fontsize=11, fontweight="bold", loc="left", pad=8
    )
    ax3.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)
    ax3.set_xlim(0, total_sec)

    fig.suptitle(
        f"{title_prefix}: Second-Level Prosodic & Spectral Decomposition (0–{total_sec}s)",
        color="#38bdf8",
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )

    plt.tight_layout(rect=[0.015, 0.015, 0.985, 0.945], h_pad=1.6)
    plt.savefig(output_path, facecolor=fig.get_facecolor(), dpi=220)
    plt.close(fig)
    print(f"成功輸出 Audio 視覺化展示圖：{output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="生成 Audio Modality（人聲門控波形、64-bin Log-Mel 頻譜與語音突顯脈衝）視覺化展示圖"
    )
    parser.add_argument("input_path", type=str, help="輸入的 MP4 影片或 WAV 音訊路徑")
    parser.add_argument(
        "--max-sec",
        type=float,
        default=30.0,
        help="最多視覺化的秒數（預設前 30.0 秒，讓逐秒脈衝柱狀圖更清晰）",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="audio_modality_demo.png",
        help="輸出的 PNG 圖檔路徑",
    )
    args = parser.parse_args()

    sr, audio = extract_audio_16k_mono(args.input_path)
    feat = compute_acoustic_features(sr, audio, max_sec=args.max_sec)
    render_acoustic_dashboard(feat, args.out)


if __name__ == "__main__":
    main()
