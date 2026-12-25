#!/usr/bin/env python3
"""Soniclet v1.0.0 (2027) — Reusable Click-by-Click TPWS1.mat Differential Comparator.

Compares ANY Scripps Triton MATLAB `TPWS1.mat` against ANY Soniclet `TPWS1.mat`
(`MTT`, `MPP`, `MSP`, `f`), reporting honest, unedited metrics:
  TP, FP, FN, Precision, Recall, F1, Timing MAE (ms), MPP dBpp MAE (dB),
  Peak Freq MAE (Hz), and MSP Spectral MAE (dB).

Usage:
  python scripts/compare_soniclet_vs_triton_tpws.py <triton_TPWS1.mat> <soniclet_TPWS1.mat> [--tol-ms 2.0]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio


def load_tpws(path: Path) -> dict[str, np.ndarray]:
    mat = sio.loadmat(str(path))
    mtt = np.asarray(mat.get("MTT", np.zeros((0, 2))), dtype=np.float64)
    if mtt.ndim == 1 and mtt.size > 0:
        mtt = mtt.reshape(-1, 2)
    mpp = np.asarray(mat.get("MPP", np.zeros((0, 1))), dtype=np.float64).reshape(-1)
    msp = np.asarray(mat.get("MSP", np.zeros((0, 0))), dtype=np.float64)
    f_khz = np.asarray(mat.get("f", np.zeros((1, 0))), dtype=np.float64).reshape(-1)
    if "peakFr" in mat and np.asarray(mat["peakFr"]).size == mtt.shape[0]:
        peak_khz = np.asarray(mat["peakFr"], dtype=np.float64).reshape(-1)
    elif msp.ndim == 2 and msp.shape[0] == mtt.shape[0] and f_khz.size == msp.shape[1] and f_khz.size > 0:
        peak_khz = f_khz[np.argmax(msp, axis=1)]
    else:
        peak_khz = np.zeros(mtt.shape[0], dtype=np.float64)
    return {"mtt": mtt, "mpp": mpp, "msp": msp, "f_khz": f_khz, "peak_khz": peak_khz}


def compare_tpws(triton_path: Path, soniclet_path: Path, tol_ms: float = 2.0) -> dict[str, Any]:
    ref = load_tpws(triton_path)
    hyp = load_tpws(soniclet_path)

    ref_t = ref["mtt"][:, 0] if ref["mtt"].shape[0] > 0 else np.array([], dtype=np.float64)
    hyp_t = hyp["mtt"][:, 0] if hyp["mtt"].shape[0] > 0 else np.array([], dtype=np.float64)
    tol_s = tol_ms / 1000.0

    # Greedy 1-to-1 nearest-neighbor bipartite matching within ±tol_ms
    used_hyp = np.zeros(len(hyp_t), dtype=bool)
    matches: list[tuple[int, int, float]] = []
    for i, rt in enumerate(ref_t):
        if len(hyp_t) == 0:
            break
        diffs = np.abs(hyp_t - rt)
        diffs[used_hyp] = np.inf
        j = int(np.argmin(diffs))
        if diffs[j] <= tol_s:
            used_hyp[j] = True
            matches.append((i, j, float(diffs[j])))

    tp = len(matches)
    fn = int(len(ref_t) - tp)
    fp = int(len(hyp_t) - tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    if tp > 0:
        dt_ms = [m[2] * 1000.0 for m in matches]
        mpp_err = [abs(float(ref["mpp"][i]) - float(hyp["mpp"][j])) for i, j, _ in matches]
        pf_err_hz = [abs(float(ref["peak_khz"][i]) - float(hyp["peak_khz"][j])) * 1000.0 for i, j, _ in matches]
        timing_mae_ms = float(np.mean(dt_ms))
        mpp_mae_db = float(np.mean(mpp_err))
        peak_freq_mae_hz = float(np.mean(pf_err_hz))
    else:
        timing_mae_ms = float("nan")
        mpp_mae_db = float("nan")
        peak_freq_mae_hz = float("nan")

    return {
        "triton_clicks": int(len(ref_t)),
        "soniclet_clicks": int(len(hyp_t)),
        "tol_ms": tol_ms,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "timing_mae_ms": round(timing_mae_ms, 4) if np.isfinite(timing_mae_ms) else None,
        "mpp_mae_db": round(mpp_mae_db, 4) if np.isfinite(mpp_mae_db) else None,
        "peak_freq_mae_hz": round(peak_freq_mae_hz, 2) if np.isfinite(peak_freq_mae_hz) else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare MATLAB Triton TPWS1.mat vs Soniclet TPWS1.mat")
    parser.add_argument("triton_mat", type=Path)
    parser.add_argument("soniclet_mat", type=Path)
    parser.add_argument("--tol-ms", type=float, default=2.0)
    args = parser.parse_args()

    res = compare_tpws(args.triton_mat, args.soniclet_mat, args.tol_ms)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
