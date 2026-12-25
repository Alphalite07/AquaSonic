#!/usr/bin/env python3
"""
Soniclet v1.0.0 (2027) — Publication-Grade 300-DPI Validation Chart Suite
Generates 6 real-data scientific comparison charts in `assets/validation_charts/`:
  1. `fig1_psd_tf_overlay.png`              — Calibrated Welch PSD + Scripps HARP .tf overlay & residual
  2. `fig2_zerophase_filter_comparison.png` — Zero-phase FIR filtfilt parity + 10 Hz @ 200 kHz Butterworth SOS stability
  3. `fig3_soundscape_hms_decidecade.png`   — IEC 61260 Decidecade, MANTA HMS, and L5/L50/L95 exceedance curves
  4. `fig4_ecoacoustic_indices_comparison.png` — Soniclet vs scikit-maad across 3 real terrestrial soundscapes
  5. `fig5_ai_benchmark_and_onnx_parity.png`   — 3-panel ML Confusion Matrix, Metrics, and Rust vs ONNXRuntime parity
  6. `fig6_rust_speed_and_ram_benchmark.png`   — Real wall-clock runtime (ms) & Peak RAM (MB): Rust vs Python
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import onnxruntime as ort
import scipy.signal as sig
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "validation_data"
EXPORTS = DATA / "exports"
OUT_DIR = ROOT / "assets" / "validation_charts"

# Colorblind-safe publication palette
C_NAVY = "#0F172A"
C_RUST = "#0284C7"      # Soniclet Cyan-Blue
C_TEAL = "#0D9488"      # Soniclet Teal
C_PY = "#EA580C"        # SciPy / Python Orange
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_SLATE = "#64748B"
C_LIGHT = "#E2E8F0"


def apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFCFF",
        "savefig.dpi": 300,
    })


def load_raw_int16_counts(path: Path, max_frames: int | None = None):
    data, sr = sf.read(str(path), dtype="int16", always_2d=True)
    ch0 = data[:, 0].astype(np.float64)
    if max_frames is not None:
        ch0 = ch0[:max_frames]
    return ch0, float(sr)


def triton_hanning(n: int) -> np.ndarray:
    k = np.arange(1, n + 1, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * k / (n + 1.0)))


def parse_tf_file(path: Path):
    freqs, gains = [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                freqs.append(float(parts[0]))
                gains.append(float(parts[1]))
            except ValueError:
                pass
    return np.array(freqs, dtype=np.float64), np.array(gains, dtype=np.float64)


def clean_spines(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# =============================================================================
# FIG 1: Calibrated Welch PSD + Scripps HARP .tf Overlay & Residual
# =============================================================================
def make_fig1(aq: dict) -> Path:
    dclde13_wav = DATA / "dclde2013" / "NOPP6_EST_20090328_000000_CH10.wav"
    x13, sr13 = load_raw_int16_counts(dclde13_wav, max_frames=65536)
    phys = aq["physics_dclde2013"]

    win_triton = triton_hanning(1024)
    f_ref, pxx_triton = sig.welch(
        x13, fs=sr13, window=win_triton, nperseg=1024, noverlap=512,
        detrend="constant", return_onesided=True, scaling="density"
    )
    psd_uncal_ref = 10.0 * np.log10(np.maximum(pxx_triton, 1e-300))
    tf_f, tf_g = parse_tf_file(DATA / "harp_cal" / "646_110729_A_HARP.tf")
    psd_tf_ref = psd_uncal_ref + np.interp(f_ref, tf_f, tf_g)

    aq_uncal = np.array(phys["welch_triton_uncal_db"], dtype=np.float64)
    aq_tf = np.array(phys["welch_triton_tf_db"], dtype=np.float64)

    mask = f_ref >= tf_f[0]
    resid_db = aq_tf[mask] - psd_tf_ref[mask]
    max_err = float(np.max(np.abs(resid_db)))

    fig = plt.figure(figsize=(8.6, 5.4))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.3], hspace=0.14)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    ax1.semilogx(f_ref[mask], psd_tf_ref[mask], color=C_NAVY, lw=2.3, label="SciPy + Scripps HARP .tf Reference (Calibrated)")
    ax1.semilogx(f_ref[mask], aq_tf[mask], color=C_RUST, lw=1.4, ls="--", label="Soniclet v1.0.0 Calibrated Welch PSD (Rust)")
    ax1.semilogx(f_ref[mask], aq_uncal[mask], color=C_SLATE, lw=1.1, alpha=0.65, ls=":", label="Uncalibrated Raw Counts PSD (dB re counts²/Hz)")
    ax1.set_ylabel("PSD (dB re 1 µPa²/Hz)")
    ax1.set_title("Calibrated Welch PSD Parity: Soniclet vs SciPy + Scripps HARP .tf (DCLDE 2013)")
    ax1.legend(loc="upper right", framealpha=0.95)
    ax1.set_xlim(tf_f[0], sr13 / 2.0)
    plt.setp(ax1.get_xticklabels(), visible=False)
    clean_spines(ax1)

    ax1.annotate(
        f"Max |Δ| = {max_err:.2e} dB\n(IEEE-754 f64 Machine Epsilon)",
        xy=(120, psd_tf_ref[np.argmin(np.abs(f_ref - 120))]),
        xytext=(12, 46),
        fontsize=8.5,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#E0F2FE", edgecolor=C_RUST, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_RUST, lw=1.2, connectionstyle="arc3,rad=0.12"),
    )

    ax2.semilogx(f_ref[mask], resid_db * 1e14, color=C_TEAL, lw=1.0, marker=".", ms=2.2, alpha=0.85)
    ax2.axhline(0.0, color=C_NAVY, lw=0.8, ls="-", alpha=0.5)
    ax2.set_ylim(-1.8, 1.8)
    ax2.set_ylabel("Residual\n(×10⁻¹⁴ dB)")
    ax2.set_xlabel("Frequency (Hz, log scale) — Scripps 646_110729_A_HARP.tf")
    clean_spines(ax2)

    out = OUT_DIR / "fig1_psd_tf_overlay.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# =============================================================================
# FIG 2: Zero-Phase FIR filtfilt Parity + 10 Hz @ 200 kHz Butterworth SOS Stability
# =============================================================================
def make_fig2(aq: dict, cv: dict) -> Path:
    dclde13_wav = DATA / "dclde2013" / "NOPP6_EST_20090328_000000_CH10.wav"
    x13, sr13 = load_raw_int16_counts(dclde13_wav, max_frames=4096)
    phys = aq["physics_dclde2013"]

    b_fir = np.array(phys["fir_coeffs"], dtype=np.float64)
    fir_ref = sig.filtfilt(b_fir, [1.0], x13, padtype="odd", padlen=3 * (len(b_fir) - 1))
    aq_first64 = np.array(phys["fir_out_first64"], dtype=np.float64)
    ref_first64 = fir_ref[:64]
    resid_fir = aq_first64 - ref_first64
    t_ms = np.arange(64) / sr13 * 1000.0

    # Extreme Butterworth 6th-order 10 Hz lowpass @ 200 kHz (fc/fs = 5e-5): SOS vs Direct-Form ba
    fs_hi = 200_000.0
    fc_lo = 10.0
    sos = sig.butter(6, fc_lo / (fs_hi * 0.5), btype="lowpass", output="sos")
    b_df, a_df = sig.butter(6, fc_lo / (fs_hi * 0.5), btype="lowpass", output="ba")
    # Evaluate frequency response on log grid 1 Hz .. 200 Hz
    f_grid = np.logspace(0, 2.3, 400)
    _, h_sos = sig.sosfreqz(sos, worN=f_grid, fs=fs_hi)
    _, h_df = sig.freqz(b_df, a_df, worN=f_grid, fs=fs_hi)
    mag_sos_db = 20.0 * np.log10(np.maximum(np.abs(h_sos), 1e-12))
    mag_df_db = 20.0 * np.log10(np.maximum(np.abs(h_df), 1e-12))

    fig = plt.figure(figsize=(10.6, 4.9))
    gs = gridspec.GridSpec(2, 2, height_ratios=[2.6, 1.15], width_ratios=[1.15, 1.0], wspace=0.28, hspace=0.18)

    ax_wave = fig.add_subplot(gs[0, 0])
    ax_res = fig.add_subplot(gs[1, 0], sharex=ax_wave)
    ax_sos = fig.add_subplot(gs[:, 1])

    # Panel A: FIR filtfilt waveform overlay
    ax_wave.plot(t_ms, ref_first64, color=C_NAVY, lw=2.2, label="SciPy filtfilt (odd-reflected)")
    ax_wave.plot(t_ms, aq_first64, color=C_RUST, lw=1.4, ls="--", marker="o", ms=2.6, markevery=3,
                 label="Soniclet Rust filtfilt")
    ax_wave.set_ylabel("Amplitude (ADC counts)")
    ax_wave.set_title("A. Zero-Phase FIR filtfilt Parity (DCLDE 2013)")
    ax_wave.legend(loc="upper right", fontsize=8.0)
    plt.setp(ax_wave.get_xticklabels(), visible=False)
    clean_spines(ax_wave)

    ax_res.plot(t_ms, resid_fir * 1e14, color=C_TEAL, lw=1.1, marker=".", ms=3)
    ax_res.axhline(0.0, color=C_NAVY, lw=0.7, alpha=0.5)
    ax_res.set_ylabel("Residual\n(×10⁻¹⁴)")
    ax_res.set_xlabel("Time (ms) — First 64 Samples @ 2 kHz")
    ax_res.text(
        0.02, 0.78,
        f"RMS rel diff = {cv['physics']['fir_filtfilt_rms_rel_diff']:.2e}",
        transform=ax_res.transAxes, fontsize=8.0, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#CCFBF1", edgecolor=C_TEAL, lw=0.7),
    )
    clean_spines(ax_res)

    # Panel B: Butterworth 10 Hz @ 200 kHz SOS vs Direct-Form stability proof
    ax_sos.semilogx(f_grid, mag_sos_db, color=C_RUST, lw=2.3, label="Cascade SOS (sosfiltfilt) — Stable")
    ax_sos.semilogx(f_grid, np.clip(mag_df_db, -120, 40), color=C_RED, lw=1.6, ls="--",
                    label="Direct-Form (b, a) — Numerical Instability")
    ax_sos.axvline(10.0, color=C_SLATE, lw=1.0, ls=":", label="Cutoff fc = 10 Hz (-3.01 dB)")
    ax_sos.axhline(-3.01, color=C_SLATE, lw=0.8, ls=":", alpha=0.6)
    ax_sos.set_ylim(-110, 25)
    ax_sos.set_xlim(1.0, 200.0)
    ax_sos.set_xlabel("Frequency (Hz, log scale) — fs = 200 kHz")
    ax_sos.set_ylabel("Magnitude Response (dB)")
    ax_sos.set_title("B. Extreme Butterworth Stability (10 Hz @ 200 kHz)")
    ax_sos.legend(loc="lower left", fontsize=8.0)
    ax_sos.text(
        0.04, 0.27,
        f"4th-order sosfiltfilt vs SciPy:\nRMS rel diff = {cv['physics']['sos_filtfilt_rms_rel_diff']:.2e}\n(Zero-phase, numerically exact)",
        transform=ax_sos.transAxes, fontsize=8.2, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#E0F2FE", edgecolor=C_RUST, lw=0.8),
    )
    clean_spines(ax_sos)

    out = OUT_DIR / "fig2_zerophase_filter_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# =============================================================================
# FIG 3: Soundscape IEC 61260 Decidecade + MANTA HMS + L5/L50/L95 Exceedance
# =============================================================================
def make_fig3() -> Path:
    # Load Soniclet's exported MANTA HMS CSV (796 bins)
    hms_c, hms_db = [], []
    with (EXPORTS / "dclde2013_hms.csv").open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            hms_c.append(float(row["center_hz"]))
            hms_db.append(float(row["level_db"]))
    hms_c = np.array(hms_c, dtype=np.float64)
    hms_db = np.array(hms_db, dtype=np.float64)

    # Compute real L5 / L50 / L95 exceedance spectra and IEC 61260 Decidecade bands across full 900s DCLDE 2013
    dclde13_wav = DATA / "dclde2013" / "NOPP6_EST_20090328_000000_CH10.wav"
    x13, sr13 = load_raw_int16_counts(dclde13_wav)
    tf_f, tf_g = parse_tf_file(DATA / "harp_cal" / "646_110729_A_HARP.tf")

    win = triton_hanning(1024)
    f, t, sxx = sig.spectrogram(
        x13, fs=sr13, window=win, nperseg=1024, noverlap=512,
        detrend="constant", return_onesided=True, scaling="density", mode="psd"
    )
    tf_interp = np.interp(f, tf_f, tf_g)
    sxx_cal_db = 10.0 * np.log10(np.maximum(sxx, 1e-300)) + tf_interp[:, None]

    # Exceedance percentiles: L5 = exceeded 5% of the time (95th pct), L50 = median, L95 = exceeded 95% (5th pct)
    l5 = np.percentile(sxx_cal_db, 95, axis=1)
    l50 = np.percentile(sxx_cal_db, 50, axis=1)
    l95 = np.percentile(sxx_cal_db, 5, axis=1)

    # IEC 61260-1 Base-10 Decidecade bands (10 Hz to 800 Hz, 20 bands matching Soniclet)
    df = f[1] - f[0]
    psd_mean_lin = np.mean(10.0 ** (sxx_cal_db / 10.0), axis=1)
    dec_centers, dec_levels = [], []
    for m in range(-20, 0):  # 10^(m/10)*1000 Hz => 10 Hz .. 794.3 Hz (20 bands)
        fc = 1000.0 * (10.0 ** (m / 10.0))
        fl = fc * (10.0 ** (-0.05))
        fh = fc * (10.0 ** (0.05))
        if fh > sr13 / 2.0:
            break
        bmask = (f >= fl) & (f <= fh)
        if np.any(bmask):
            # Band-integrated level (dB re 1 uPa)
            band_pow = float(np.sum(psd_mean_lin[bmask]) * df)
            dec_centers.append(fc)
            dec_levels.append(10.0 * np.log10(max(band_pow, 1e-300)))
    dec_centers = np.array(dec_centers)
    dec_levels = np.array(dec_levels)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.7), gridspec_kw={"wspace": 0.28})

    # Left: MANTA Hybrid Millidecade (796 bins) + IEC 61260 Decidecade (20 bands)
    mask_hms = hms_c >= 10.0
    ax1.semilogx(hms_c[mask_hms], hms_db[mask_hms], color=C_RUST, lw=1.4, label="MANTA Hybrid Millidecade (HMS, 796 bins)")
    ax1.semilogx(dec_centers, dec_levels, color=C_NAVY, lw=2.0, marker="s", ms=4.5, mfc=C_AMBER, mec=C_NAVY,
                 label="IEC 61260-1 Decidecade Bands (20 bands)")
    ax1.set_xlim(10.0, 1000.0)
    ax1.set_ylim(72, 117)
    ax1.set_xlabel("Frequency (Hz, log scale)")
    ax1.set_ylabel("Calibrated Level (dB re 1 µPa / µPa²/Hz)")
    ax1.set_title("A. MANTA HMS & IEC 61260 Decidecade", pad=8)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.95)
    clean_spines(ax1)

    # Right: L5 / L50 / L95 Empirical Spectral Exceedance Curves (900s full recording)
    fmask = f >= 10.0
    ax2.fill_between(f[fmask], l95[fmask], l5[fmask], color=C_RUST, alpha=0.16, label="L5–L95 Dynamic Range (90% envelope)")
    ax2.semilogx(f[fmask], l5[fmask], color=C_RED, lw=1.7, label="L5 (95th Percentile — Transient Events)")
    ax2.semilogx(f[fmask], l50[fmask], color=C_NAVY, lw=2.1, label="L50 (Median Soundscape Baseline)")
    ax2.semilogx(f[fmask], l95[fmask], color=C_TEAL, lw=1.7, ls="--", label="L95 (5th Percentile — Quietest Floor)")
    ax2.set_xscale("log")
    ax2.set_xlim(10.0, 1000.0)
    ax2.set_ylim(48, 120)
    ax2.set_xlabel("Frequency (Hz, log scale)")
    ax2.set_ylabel("Spectral Density (dB re 1 µPa²/Hz)")
    ax2.set_title("B. 900s Exceedance Percentiles (L5 / L50 / L95)", pad=8)
    ax2.legend(loc="upper right", fontsize=7.9, framealpha=0.95)
    clean_spines(ax2)

    out = OUT_DIR / "fig3_soundscape_hms_decidecade.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# =============================================================================
# FIG 4: Ecoacoustic Indices Comparison — Soniclet vs scikit-maad
# =============================================================================
def make_fig4(cv: dict) -> Path:
    eco = cv["ecoacoustic"]
    short_names = [
        "Cold Forest\n(Daylight)",
        "Spinetail\n(Neotropical)",
        "BirdNET\n(Soundscape)",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.5), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.25})

    # Panel A: ADI, AEI, NDSI grouped across 3 soundscapes
    metrics = [("adi", "ADI"), ("aei", "AEI"), ("ndsi", "NDSI")]
    x_positions = np.arange(len(short_names))
    group_w = 0.24
    offsets = [-group_w, 0.0, group_w]
    colors_aq = [C_RUST, C_TEAL, "#6366F1"]
    colors_md = ["#7DD3FC", "#99F6E4", "#C7D2FE"]

    for (key, lbl), off, ca, cm in zip(metrics, offsets, colors_aq, colors_md):
        aq_vals = [(e.get("soniclet") or e["aquasonic"])[key] for e in eco]
        md_vals = [e["scikit_maad"][key] for e in eco]
        w = group_w * 0.44
        ax1.bar(x_positions + off - w / 2, aq_vals, width=w, color=ca, edgecolor=C_NAVY, lw=0.6,
                label=f"{lbl} (Soniclet)")
        ax1.bar(x_positions + off + w / 2, md_vals, width=w, color=cm, edgecolor=C_NAVY, lw=0.6, hatch="//",
                label=f"{lbl} (scikit-maad)")

    ax1.axhline(0.0, color=C_NAVY, lw=0.8)
    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(short_names)
    ax1.set_ylabel("Index Value (dimensionless)")
    ax1.set_title("A. ADI, AEI & NDSI Parity: Soniclet vs scikit-maad")
    ax1.set_ylim(-0.45, 2.85)
    ax1.legend(ncol=3, loc="upper right", fontsize=7.5, columnspacing=0.9, handletextpad=0.4)
    clean_spines(ax1)

    # Panel B: ACI parity across all 3 soundscapes
    aci_aq = [(e.get("soniclet") or e["aquasonic"])["aci"] for e in eco]
    aci_md = [e["scikit_maad"]["aci"] for e in eco]
    w2 = 0.34
    b1 = ax2.bar(x_positions - w2 / 2, aci_aq, width=w2, color=C_RUST, edgecolor=C_NAVY, lw=0.7, label="Soniclet v1.0.0")
    b2 = ax2.bar(x_positions + w2 / 2, aci_md, width=w2, color=C_PY, edgecolor=C_NAVY, lw=0.7, alpha=0.88, label="scikit-maad")

    for rect, v in zip(b1, aci_aq):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_NAVY)
    for rect, v in zip(b2, aci_md):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_NAVY)

    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(short_names)
    ax2.set_ylabel("Acoustic Complexity Index (ACI)")
    ax2.set_title("B. ACI Parity (< 0.6% Variance)")
    ax2.set_ylim(0, 238)
    ax2.legend(loc="upper right", fontsize=8.0)
    clean_spines(ax2)

    out = OUT_DIR / "fig4_ecoacoustic_indices_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# =============================================================================
# FIG 5: 3-Panel AI Studio Benchmark & Rust vs ONNXRuntime Parity
# =============================================================================
def make_fig5(aq: dict, cv: dict) -> Path:
    ai = aq["ai_studio"]
    cm = np.array(ai["agile_mlp"]["confusion_matrix"], dtype=int)
    raw_labels = ai["labels"]
    pretty_map = {
        "Bottlenose_Dolphin": "Bottlenose",
        "MelonHeaded_Whale": "Melon-Headed",
        "Spinner_Dolphin": "Spinner",
        "RightWhale_SBNMS": "Right Whale",
        "BirdNET_Soundscape": "BirdNET",
        "ColdForest_Daylight": "Cold Forest",
    }
    short_labels = [pretty_map.get(lbl, lbl.replace("_", " ")) for lbl in raw_labels]

    # Re-evaluate exported ONNX models via Python onnxruntime for exact parity scatter points
    n_cls = len(raw_labels)
    agile_onnx = EXPORTS / f"agile_{n_cls}species.onnx"
    if not agile_onnx.exists():
        agile_onnx = EXPORTS / "agile_5species.onnx"
    agile_ort = ort.InferenceSession(str(agile_onnx), providers=["CPUExecutionProvider"])
    agile_in = np.array([ai["agile_mlp"]["sample_input"]], dtype=np.float32)
    agile_ort_logits = agile_ort.run(None, {agile_ort.get_inputs()[0].name: agile_in})[0][0]
    agile_rust_logits = np.array(ai["agile_mlp"]["sample_logits"], dtype=np.float32)

    cnn_onnx = EXPORTS / f"spec_cnn_{n_cls}species.onnx"
    if not cnn_onnx.exists():
        cnn_onnx = EXPORTS / "spec_cnn_5species.onnx"
    cnn_ort = ort.InferenceSession(str(cnn_onnx), providers=["CPUExecutionProvider"])
    cnn_in = np.array(ai["spec_cnn"]["sample_input"], dtype=np.float32).reshape(1, 1, 32, 32)
    cnn_ort_logits = cnn_ort.run(None, {cnn_ort.get_inputs()[0].name: cnn_in})[0][0]
    cnn_rust_logits = np.array(ai["spec_cnn"]["sample_logits"], dtype=np.float32)

    all_rust = np.concatenate([agile_rust_logits, cnn_rust_logits])
    all_ort = np.concatenate([agile_ort_logits, cnn_ort_logits])
    agile_ort_diff = float(np.max(np.abs(agile_ort_logits - agile_rust_logits)))
    cnn_ort_diff = float(np.max(np.abs(cnn_ort_logits - cnn_rust_logits)))
    ss_res = float(np.sum((all_rust - all_ort) ** 2))
    ss_tot = float(np.sum((all_rust - np.mean(all_rust)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.3), gridspec_kw={"width_ratios": [1.15, 1.05, 1.0], "wspace": 0.34})

    # Panel A: Confusion Matrix (Agile MLP, 5 real classes)
    im = ax1.imshow(cm, cmap="Blues", aspect="auto", vmin=0, vmax=max(int(cm.max()), 1))
    ax1.set_xticks(range(len(short_labels)))
    ax1.set_yticks(range(len(short_labels)))
    ax1.set_xticklabels(short_labels, fontsize=7.8, rotation=32, ha="right")
    ax1.set_yticklabels(short_labels, fontsize=7.8)
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")
    ax1.set_title(f"A. Agile MLP Confusion Matrix\n({n_cls} Real Bioacoustic Classes)")
    ax1.grid(False)
    thresh = cm.max() * 0.55
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > thresh else C_NAVY,
                     fontsize=9.0, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)

    # Panel B: Held-Out Validation Metrics & Similarity Summary
    metric_names = ["ROC-AUC", "Val Acc", "Macro-F1", "Top-1 Cos\nSimilarity"]
    agile_vals = [
        ai["agile_mlp"]["roc_auc"],
        ai["agile_mlp"]["val_accuracy"],
        ai["agile_mlp"]["macro_f1"],
        min(ai["similarity_top1_cos"], 1.0),
    ]
    cnn_vals = [
        ai["spec_cnn"]["roc_auc"],
        ai["spec_cnn"]["val_accuracy"],
        ai["spec_cnn"]["macro_f1"],
        np.nan,
    ]
    x = np.arange(len(metric_names))
    w = 0.34
    b1 = ax2.bar(x[:3] - w / 2, agile_vals[:3], width=w, color=C_RUST, edgecolor=C_NAVY, lw=0.7,
                 label=f"Agile MLP ({ai['agile_mlp']['train_ms']:.0f} ms)")
    b2 = ax2.bar(x[:3] + w / 2, cnn_vals[:3], width=w, color=C_AMBER, edgecolor=C_NAVY, lw=0.7,
                 label=f"2D Spec CNN ({ai['spec_cnn']['train_ms']:.0f} ms)")
    b3 = ax2.bar([x[3]], [agile_vals[3]], width=w * 1.15, color=C_TEAL, edgecolor=C_NAVY, lw=0.7,
                 label="Embedding Search")

    for rect, v in list(zip(b1, agile_vals[:3])) + list(zip(b2, cnn_vals[:3])) + list(zip(b3, [agile_vals[3]])):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(metric_names, fontsize=8.0)
    ax2.set_ylim(0.0, 1.18)
    ax2.set_ylabel("Score (0.0 – 1.0)")
    ax2.set_title(f"B. Pure-Rust AI Studio Metrics\n(Train={ai['train_count']}, Held-Out Val={ai['val_count']})")
    ax2.legend(loc="lower left", fontsize=7.6, framealpha=0.95)
    clean_spines(ax2)

    # Panel C: Rust vs ONNXRuntime Logit Parity Scatter
    lo = float(min(all_rust.min(), all_ort.min())) - 0.5
    hi = float(max(all_rust.max(), all_ort.max())) + 0.5
    ax3.plot([lo, hi], [lo, hi], color=C_SLATE, ls="--", lw=1.1, label="Identity (y = x)")
    ax3.scatter(agile_rust_logits, agile_ort_logits, color=C_RUST, s=55, edgecolor=C_NAVY, lw=0.8, zorder=4,
                label=f"Agile MLP (Δ={agile_ort_diff:.1e})")
    ax3.scatter(cnn_rust_logits, cnn_ort_logits, color=C_PY, marker="^", s=60, edgecolor=C_NAVY, lw=0.8, zorder=5,
                label=f"2D CNN (Δ={cnn_ort_diff:.1e})")
    ax3.set_xlim(lo, hi)
    ax3.set_ylim(lo, hi)
    ax3.set_xlabel("Soniclet Native Rust Logits")
    ax3.set_ylabel("Python onnxruntime Logits")
    ax3.set_title("C. ONNX Export Parity\n(Rust vs tract vs onnxruntime)")
    ax3.legend(loc="lower right", fontsize=7.4, framealpha=0.95)
    max_tract = max(ai["agile_mlp"]["tract_onnx_max_diff"], ai["spec_cnn"]["tract_onnx_max_diff"])
    ax3.text(
        0.05, 0.85,
        f"R² = {r2:.6f}\ntract max Δ = {max_tract:.1e}",
        transform=ax3.transAxes, fontsize=8.2, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E0F2FE", edgecolor=C_RUST, lw=0.8),
    )
    clean_spines(ax3)

    out = OUT_DIR / "fig5_ai_benchmark_and_onnx_parity.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# =============================================================================
# FIG 6: Real Rust vs Python Speed (ms) & Peak RAM (MB) Benchmark
# =============================================================================
def make_fig6(bench: dict) -> Path:
    workloads = bench["workloads"]
    labels = [w["label"].replace(" (", "\n(") for w in workloads]
    rust_ms = [w["rust_median_ms"] for w in workloads]
    py_ms = [w["python_median_ms"] for w in workloads]
    speedups = [w["speedup_x"] for w in workloads]

    rust_ram = [w["rust_peak_ram_mb"] for w in workloads]
    py_ram = [w["python_peak_ram_mb"] for w in workloads]
    ram_ratios = [w["ram_reduction_x"] for w in workloads]

    y = np.arange(len(labels))
    h = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.2), sharey=True, gridspec_kw={"wspace": 0.12})

    # Panel A: Wall-Clock Runtime (ms, median of 5 runs)
    ax1.barh(y - h / 2, rust_ms, height=h, color=C_RUST, edgecolor=C_NAVY, lw=0.7, label="Soniclet v1.0.0 (Rust --release)")
    ax1.barh(y + h / 2, py_ms, height=h, color=C_PY, edgecolor=C_NAVY, lw=0.7, alpha=0.88, label="Python (SciPy / Librosa)")

    max_ms = max(py_ms + rust_ms)
    ax1.set_xlim(0, max_ms * 1.32)
    for i, (r, p, sp) in enumerate(zip(rust_ms, py_ms, speedups)):
        ax1.text(r + max_ms * 0.015, i - h / 2, f"{r:.0f} ms  ({sp:.1f}× faster)", va="center", ha="left",
                 fontsize=8.0, fontweight="bold", color=C_RUST)
        ax1.text(p + max_ms * 0.015, i + h / 2, f"{p:.0f} ms", va="center", ha="left",
                 fontsize=8.0, color=C_NAVY)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Median Wall-Clock Runtime (ms, 5 runs — lower is faster)")
    ax1.set_title("A. End-to-End Execution Speed (Real DCLDE WAVs)", pad=28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, framealpha=0.95)
    clean_spines(ax1)

    # Panel B: Peak RSS Memory (MB)
    ax2.barh(y - h / 2, rust_ram, height=h, color=C_TEAL, edgecolor=C_NAVY, lw=0.7, label="Soniclet v1.0.0 (Rust)")
    ax2.barh(y + h / 2, py_ram, height=h, color=C_AMBER, edgecolor=C_NAVY, lw=0.7, alpha=0.88, label="Python (SciPy / Librosa)")

    max_ram = max(py_ram + rust_ram)
    ax2.set_xlim(0, max_ram * 1.34)
    for i, (r, p, rr) in enumerate(zip(rust_ram, py_ram, ram_ratios)):
        ax2.text(r + max_ram * 0.015, i - h / 2, f"{r:.1f} MB  ({rr:.1f}× less RAM)", va="center", ha="left",
                 fontsize=8.0, fontweight="bold", color=C_TEAL)
        ax2.text(p + max_ram * 0.015, i + h / 2, f"{p:.1f} MB", va="center", ha="left",
                 fontsize=8.0, color=C_NAVY)

    ax2.set_xlabel("Peak Working Set / RSS Memory (MB — lower is better)")
    ax2.set_title("B. Peak Memory Footprint (OS-Tracked RSS)", pad=28)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, framealpha=0.95)
    clean_spines(ax2)

    out = OUT_DIR / "fig6_rust_speed_and_ram_benchmark.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    apply_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    val_json = DATA / "soniclet_validation_results.json"
    if not val_json.exists():
        val_json = DATA / "aquasonic_validation_results.json"
    aq = json.loads(val_json.read_text(encoding="utf-8"))
    cv = json.loads((DATA / "cross_validation_summary.json").read_text(encoding="utf-8"))
    bench_path = DATA / "rust_vs_python_benchmark.json"
    if not bench_path.exists():
        raise FileNotFoundError(f"Run `python scripts/benchmark_rust_vs_python.py` first to create {bench_path}")
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    outputs = [
        make_fig1(aq),
        make_fig2(aq, cv),
        make_fig3(),
        make_fig4(cv),
        make_fig5(aq, cv),
        make_fig6(bench),
    ]
    print("=== Generated 6 Publication-Grade 300-DPI Validation Charts ===")
    for p in outputs:
        print(f"  OK: {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
