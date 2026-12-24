#!/usr/bin/env python3
"""
AquaSonic v1.0.0 (2027) — Real Rust vs Python (SciPy / Librosa) Speed & Peak RAM Benchmark

Measures REAL wall-clock execution time (ms, median of 5 runs) and peak RSS memory (MB)
comparing AquaSonic's native Rust release binary (`target/release/aquasonic.exe`) against
standard Python bioacoustics workflows (`scipy.signal` + `librosa`) on real open-access DCLDE
recordings:
  1. DCLDE 2013: `validation_data/dclde2013/NOPP6_EST_20090328_000000_CH10.wav` (900 s, 2 kHz)
  2. DCLDE 2011: `validation_data/dclde2011/bottlenose_palmyra_192k.wav` (10.48 s, 192 kHz)

Benchmarked workloads (all executed as isolated subprocesses for clean Peak RSS measurement):
  - Workload A: Batch LTSA / Spectrogram (`aquasonic ltsa` vs `scipy.signal.spectrogram` + binning)
  - Workload B: Calibrated Welch PSD & ISO 18405 Metrics (`aquasonic metrics` vs `scipy.signal.welch` + `librosa` spectral metrics)
  - Workload C: Band-Limited Energy Detection (`aquasonic detect --mode bled` vs SciPy STFT + rolling median SNR)

Outputs:
  - `validation_data/rust_vs_python_benchmark.json`
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "validation_data"
AQUASONIC_BIN = ROOT / "target" / "release" / ("aquasonic.exe" if os.name == "nt" else "aquasonic")

WAV_DCLDE13 = DATA / "dclde2013" / "NOPP6_EST_20090328_000000_CH10.wav"
WAV_DCLDE11 = DATA / "dclde2011" / "bottlenose_palmyra_192k.wav"
TF_HARP = DATA / "harp_cal" / "646_110729_A_HARP.tf"
OUT_JSON = DATA / "rust_vs_python_benchmark.json"

N_RUNS = 5

# ---------------------------------------------------------------------------
# Standalone Python worker scripts (executed in clean subprocesses to measure
# true wall-clock runtime and real OS peak RSS without cross-test contamination)
# ---------------------------------------------------------------------------

PY_LTSA_CODE = r"""
import sys, numpy as np, scipy.signal as sig, soundfile as sf
wav_path, out_path, nfft_s, tave_s = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
x, sr = sf.read(wav_path, dtype='int16', always_2d=True)
ch0 = x[:, 0].astype(np.float64)
k = np.arange(1, nfft_s + 1, dtype=np.float64)
win = 0.5 * (1.0 - np.cos(2.0 * np.pi * k / (nfft_s + 1.0)))
f, t, sxx = sig.spectrogram(ch0, fs=float(sr), window=win, nperseg=nfft_s, noverlap=0,
                            detrend='constant', return_onesided=True, scaling='density', mode='psd')
cols_per_bin = max(1, int(round(tave_s * sr / nfft_s)))
n_bins = max(1, sxx.shape[1] // cols_per_bin)
trimmed = sxx[:, :n_bins * cols_per_bin].reshape(sxx.shape[0], n_bins, cols_per_bin)
ltsa_db = 10.0 * np.log10(np.maximum(np.mean(trimmed, axis=2), 1e-300))
np.save(out_path, ltsa_db.astype(np.float32))
"""

PY_METRICS_SCIPY_LIBROSA_CODE = r"""
import sys, json, numpy as np, scipy.signal as sig, soundfile as sf, librosa
wav_path, tf_path, out_path, nfft_s = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
x, sr = sf.read(wav_path, dtype='int16', always_2d=True)
ch0 = x[:, 0].astype(np.float64)
k = np.arange(1, nfft_s + 1, dtype=np.float64)
win = 0.5 * (1.0 - np.cos(2.0 * np.pi * k / (nfft_s + 1.0)))
f, pxx = sig.welch(ch0, fs=float(sr), window=win, nperseg=nfft_s, noverlap=nfft_s // 2,
                   detrend='constant', return_onesided=True, scaling='density')
psd_db = 10.0 * np.log10(np.maximum(pxx, 1e-300))
# Load .tf
tf_f, tf_g = [], []
with open(tf_path, 'r', encoding='utf-8', errors='ignore') as fp:
    for line in fp:
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                tf_f.append(float(parts[0])); tf_g.append(float(parts[1]))
            except ValueError:
                pass
cal_psd_db = psd_db + np.interp(f, tf_f, tf_g)
# ISO 18405 broadband metrics + librosa spectral centroid / bandwidth / zcr
xm = ch0 - np.mean(ch0)
spl_rms = float(10.0 * np.log10(np.maximum(np.mean(xm ** 2), 1e-300)))
spl_peak = float(20.0 * np.log10(np.maximum(np.max(np.abs(xm)), 1e-300)))
sel = float(spl_rms + 10.0 * np.log10(len(ch0) / float(sr)))
y_f32 = (xm / 32768.0).astype(np.float32)
centroid = float(np.mean(librosa.feature.spectral_centroid(y=y_f32, sr=int(sr), n_fft=nfft_s)))
zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y_f32, frame_length=nfft_s)))
with open(out_path, 'w', encoding='utf-8') as fp:
    json.dump({'spl_rms': spl_rms, 'spl_peak': spl_peak, 'sel': sel,
               'centroid': centroid, 'zcr': zcr, 'psd_bins': len(cal_psd_db)}, fp)
"""

PY_BLED_CODE = r"""
import sys, json, numpy as np, scipy.signal as sig, scipy.ndimage as ndi, soundfile as sf
wav_path, out_path, low_hz, high_hz, snr_db = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
x, sr = sf.read(wav_path, dtype='int16', always_2d=True)
ch0 = x[:, 0].astype(np.float64)
nfft = 1024 if sr <= 48000 else 2048
f, t, sxx = sig.spectrogram(ch0, fs=float(sr), window='hann', nperseg=nfft, noverlap=nfft // 2,
                            detrend='constant', return_onesided=True, scaling='density', mode='psd')
band_mask = (f >= low_hz) & (f <= high_hz)
band_db = 10.0 * np.log10(np.maximum(np.sum(sxx[band_mask, :], axis=0), 1e-300))
dt = t[1] - t[0] if len(t) > 1 else 0.25
bg_frames = max(3, int(round(10.0 / dt)))
if bg_frames % 2 == 0:
    bg_frames += 1
bg = ndi.median_filter(band_db, size=bg_frames, mode='nearest')
above = (band_db - bg) >= snr_db
events = []
in_ev = False
s_idx = 0
for i, flag in enumerate(above):
    if flag and not in_ev:
        in_ev = True; s_idx = i
    elif not flag and in_ev:
        in_ev = False
        dur = (t[i - 1] - t[s_idx]) + dt
        if dur >= 0.2:
            events.append([float(t[s_idx]), float(t[i - 1] + dt)])
if in_ev:
    dur = (t[-1] - t[s_idx]) + dt
    if dur >= 0.2:
        events.append([float(t[s_idx]), float(t[-1] + dt)])
with open(out_path, 'w', encoding='utf-8') as fp:
    json.dump({'count': len(events), 'events': events}, fp)
"""


def run_and_measure(cmd: list[str], cwd: Path) -> tuple[float, float]:
    """Run subprocess and return (wall_ms, peak_rss_mb) using psutil polling + peak_wset on Windows."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    p = psutil.Process(proc.pid)
    peak_bytes = 0
    while proc.poll() is None:
        try:
            mi = p.memory_info()
            # On Windows, peak_wset is the kernel-tracked true Peak Working Set (never misses short spikes!)
            cur = getattr(mi, "peak_wset", mi.rss)
            if cur > peak_bytes:
                peak_bytes = cur
            if mi.rss > peak_bytes:
                peak_bytes = mi.rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            break
        time.sleep(0.002)

    # One final read right after poll if handle still queryable
    try:
        mi = p.memory_info()
        cur = getattr(mi, "peak_wset", mi.rss)
        if cur > peak_bytes:
            peak_bytes = cur
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

    _, stderr_bytes = proc.communicate()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        err = stderr_bytes.decode("utf-8", errors="replace")
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{err}")

    return wall_ms, peak_bytes / (1024.0 * 1024.0)


def bench_task(label: str, rust_cmd: list[str], py_cmd: list[str], n_runs: int = N_RUNS) -> dict:
    # 1 warmup run each so filesystem page cache is identical and fair
    run_and_measure(rust_cmd, ROOT)
    run_and_measure(py_cmd, ROOT)

    rust_ms_list, rust_ram_list = [], []
    py_ms_list, py_ram_list = [], []

    for _ in range(n_runs):
        rms, rram = run_and_measure(rust_cmd, ROOT)
        rust_ms_list.append(rms)
        rust_ram_list.append(rram)

        pms, pram = run_and_measure(py_cmd, ROOT)
        py_ms_list.append(pms)
        py_ram_list.append(pram)

    rust_med_ms = statistics.median(rust_ms_list)
    py_med_ms = statistics.median(py_ms_list)
    rust_med_ram = statistics.median(rust_ram_list)
    py_med_ram = statistics.median(py_ram_list)

    speedup = py_med_ms / max(rust_med_ms, 1e-6)
    ram_ratio = py_med_ram / max(rust_med_ram, 1e-6)

    print(
        f"[{label}] Rust: {rust_med_ms:.1f} ms ({rust_med_ram:.1f} MB) | "
        f"Python: {py_med_ms:.1f} ms ({py_med_ram:.1f} MB) | "
        f"Speedup: {speedup:.2f}x | RAM Reduction: {ram_ratio:.2f}x"
    )
    return {
        "label": label,
        "runs": n_runs,
        "rust_wall_ms_runs": [round(x, 2) for x in rust_ms_list],
        "python_wall_ms_runs": [round(x, 2) for x in py_ms_list],
        "rust_median_ms": round(rust_med_ms, 2),
        "python_median_ms": round(py_med_ms, 2),
        "speedup_x": round(speedup, 2),
        "rust_peak_ram_mb": round(rust_med_ram, 2),
        "python_peak_ram_mb": round(py_med_ram, 2),
        "ram_reduction_x": round(ram_ratio, 2),
    }


def main() -> None:
    if not AQUASONIC_BIN.exists():
        raise FileNotFoundError(f"Release binary not found: {AQUASONIC_BIN}. Run `cargo build --release -p aquasonic-cli` first.")
    for p in (WAV_DCLDE13, WAV_DCLDE11, TF_HARP):
        if not p.exists():
            raise FileNotFoundError(f"Required validation dataset missing: {p}")

    print("=== AquaSonic v1.0.0 — Real Rust vs Python (SciPy + Librosa) Benchmark ===")
    print(f"Binary: {AQUASONIC_BIN}")
    print(f"Host:   {platform.system()} {platform.release()} | {platform.processor()} | {os.cpu_count()} logical cores")

    with tempfile.TemporaryDirectory(prefix="aquasonic_bench_") as tmpdir:
        tmp = Path(tmpdir)
        py_ltsa_script = tmp / "py_ltsa.py"
        py_metrics_script = tmp / "py_metrics.py"
        py_bled_script = tmp / "py_bled.py"
        py_ltsa_script.write_text(PY_LTSA_CODE, encoding="utf-8")
        py_metrics_script.write_text(PY_METRICS_SCIPY_LIBROSA_CODE, encoding="utf-8")
        py_bled_script.write_text(PY_BLED_CODE, encoding="utf-8")

        workloads = []

        # 1. Batch LTSA on DCLDE 2013 (900 s, 2 kHz, 1.8M samples)
        workloads.append(
            bench_task(
                "LTSA (DCLDE 2013, 900s @ 2 kHz)",
                [
                    str(AQUASONIC_BIN), "ltsa", str(WAV_DCLDE13),
                    "-o", str(tmp / "dclde13.ltsa64"), "--tave", "5.0", "--nfft", "1024",
                ],
                [
                    sys.executable, str(py_ltsa_script),
                    str(WAV_DCLDE13), str(tmp / "dclde13_py.npy"), "1024", "5.0",
                ],
            )
        )

        # 2. Batch LTSA on DCLDE 2011 (10.48 s @ 192 kHz, 2.01M samples)
        workloads.append(
            bench_task(
                "LTSA (DCLDE 2011, 192 kHz Odontocete)",
                [
                    str(AQUASONIC_BIN), "ltsa", str(WAV_DCLDE11),
                    "-o", str(tmp / "dclde11.ltsa64"), "--tave", "0.5", "--nfft", "2048",
                ],
                [
                    sys.executable, str(py_ltsa_script),
                    str(WAV_DCLDE11), str(tmp / "dclde11_py.npy"), "2048", "0.5",
                ],
            )
        )

        # 3. Calibrated Welch PSD & ISO 18405 Metrics on DCLDE 2013 (900s)
        workloads.append(
            bench_task(
                "Calibrated Metrics (DCLDE 2013, 900s)",
                [
                    str(AQUASONIC_BIN), "metrics", str(WAV_DCLDE13),
                    "--nfft", "1024", "--tf", str(TF_HARP), "--json", str(tmp / "m13.json"),
                ],
                [
                    sys.executable, str(py_metrics_script),
                    str(WAV_DCLDE13), str(TF_HARP), str(tmp / "m13_py.json"), "1024",
                ],
            )
        )

        # 4. Calibrated Welch PSD & ISO 18405 Metrics on DCLDE 2011 (192 kHz)
        workloads.append(
            bench_task(
                "Calibrated Metrics (DCLDE 2011, 192 kHz)",
                [
                    str(AQUASONIC_BIN), "metrics", str(WAV_DCLDE11),
                    "--nfft", "2048", "--tf", str(TF_HARP), "--json", str(tmp / "m11.json"),
                ],
                [
                    sys.executable, str(py_metrics_script),
                    str(WAV_DCLDE11), str(TF_HARP), str(tmp / "m11_py.json"), "2048",
                ],
            )
        )

        # 5. Band-Limited Energy Detector (BLED) on DCLDE 2013 (900s)
        workloads.append(
            bench_task(
                "BLED Detector (DCLDE 2013, 900s)",
                [
                    str(AQUASONIC_BIN), "detect", str(WAV_DCLDE13),
                    "--mode", "bled", "--low-hz", "60", "--high-hz", "250", "--snr-db", "6",
                    "--json", str(tmp / "bled13.json"),
                ],
                [
                    sys.executable, str(py_bled_script),
                    str(WAV_DCLDE13), str(tmp / "bled13_py.json"), "60", "250", "6",
                ],
            )
        )

        # 6. Band-Limited Energy Detector (BLED) on DCLDE 2011 (192 kHz)
        workloads.append(
            bench_task(
                "BLED Detector (DCLDE 2011, 192 kHz)",
                [
                    str(AQUASONIC_BIN), "detect", str(WAV_DCLDE11),
                    "--mode", "bled", "--low-hz", "5000", "--high-hz", "25000", "--snr-db", "6",
                    "--json", str(tmp / "bled11.json"),
                ],
                [
                    sys.executable, str(py_bled_script),
                    str(WAV_DCLDE11), str(tmp / "bled11_py.json"), "5000", "25000", "6",
                ],
            )
        )

    payload = {
        "benchmark_version": "1.0.0",
        "methodology": "Isolated subprocess wall-clock median of 5 runs (1 warmup) + OS kernel Peak Working Set / RSS via psutil",
        "system": {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
        },
        "datasets": {
            "dclde2013": {"path": "validation_data/dclde2013/NOPP6_EST_20090328_000000_CH10.wav", "duration_sec": 900.0, "sample_rate_hz": 2000},
            "dclde2011": {"path": "validation_data/dclde2011/bottlenose_palmyra_192k.wav", "duration_sec": 10.48, "sample_rate_hz": 192000},
        },
        "workloads": workloads,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved real benchmark results to {OUT_JSON}")


if __name__ == "__main__":
    main()
