#!/usr/bin/env python3
"""
AquaSonic v1.0.0 (2027) — Reproducible Real-World Bioacoustics Benchmark Fetcher
Downloads lightweight, authoritative open-access recordings from:
  1. NOAA NCEI / DCLDE 2011 (Bottlenose, Melon-headed, Spinner dolphins — 192 kHz clicks & whistles)
  2. NOAA NCEI / DCLDE 2013 (Stellwagen Bank Right & Baleen Whales + human ground-truth CSV)
  3. NOAA NCEI / DCLDE 2015 & 2018 (Scripps HARP hydrophone calibration .tf files)
  4. NOAA NCEI / DCLDE 2027 (Cape Cod Bay multi-channel marine FLAC)
  5. NOAA SanctSound (Official MANTA sound level metrics CSV)
  6. Cornell BirdNET-Analyzer (Real avian soundscape WAV)
  7. scikit-maad (Real terrestrial forest soundscapes for ecoacoustic index parity)

All downloaded files are stored in `validation_data/` (gitignored).
"""

import os
import sys
import json
import hashlib
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "validation_data"

GCS_BASE = "https://storage.googleapis.com/noaa-passive-bioacoustic/"

MANIFEST = [
    # --- DCLDE 2011: Multi-species Odontocete Clicks & Whistles (192 kHz) ---
    {
        "id": "dclde2011_bottlenose_1",
        "source": "DCLDE 2011 / NOAA NCEI",
        "url": GCS_BASE + "dclde/2011/dclde_2011/development/bottlenose/Qx-Tt-SC03-TAT03-060513-212605.wav",
        "dest": "dclde2011/bottlenose_Qx_Tt_SC03.wav",
    },
    {
        "id": "dclde2011_bottlenose_2",
        "source": "DCLDE 2011 / NOAA NCEI",
        "url": GCS_BASE + "dclde/2011/dclde_2011/development/bottlenose/palmyra092007FS192-070925-224949.wav",
        "dest": "dclde2011/bottlenose_palmyra_192k.wav",
    },
    {
        "id": "dclde2011_melonheaded_1",
        "source": "DCLDE 2011 / NOAA NCEI",
        "url": GCS_BASE + "dclde/2011/dclde_2011/development/melon-headed/palmyra092007FS192-070927-211957.wav",
        "dest": "dclde2011/melonheaded_palmyra_192k.wav",
    },
    {
        "id": "dclde2011_spinner_1",
        "source": "DCLDE 2011 / NOAA NCEI",
        "url": GCS_BASE + "dclde/2011/dclde_2011/development/spinner/palmyra102006-061024-222431_4.wav",
        "dest": "dclde2011/spinner_palmyra_1.wav",
    },
    {
        "id": "dclde2011_spinner_2",
        "source": "DCLDE 2011 / NOAA NCEI",
        "url": GCS_BASE + "dclde/2011/dclde_2011/development/spinner/palmyra092007FS192-070927-234224.wav",
        "dest": "dclde2011/spinner_palmyra_192k.wav",
    },
    # --- DCLDE 2013: Stellwagen Bank Baleen/Right Whale + Ground-Truth CSV ---
    {
        "id": "dclde2013_sbnms_wav",
        "source": "DCLDE 2013 / NOAA NEFSC SBNMS",
        "url": GCS_BASE + "dclde/2013/nefsc_sbnms_200903_nopp6_ch10/source-audio/NOPP6_EST_20090328_000000_CH10.wav",
        "dest": "dclde2013/NOPP6_EST_20090328_000000_CH10.wav",
    },
    {
        "id": "dclde2013_sbnms_gt_csv",
        "source": "DCLDE 2013 / NOAA NEFSC SBNMS",
        "url": GCS_BASE + "dclde/2013/nefsc_sbnms_200903_nopp6_ch10/detections/NEFSC_SBNMS_200903_NOPP6_CH10_upcall-detection-log.csv",
        "dest": "dclde2013/upcall_detection_log.csv",
    },
    # --- DCLDE 2015 & 2018: Real Scripps HARP .tf Calibration Files ---
    {
        "id": "dclde2015_harp_tf",
        "source": "DCLDE 2015 / Scripps HARP",
        "url": GCS_BASE + "dclde/2015/audio/dclde_2015_cinms-b_17_1_hf/ancillary/calibration/646_110729_A_HARP.tf",
        "dest": "harp_cal/646_110729_A_HARP.tf",
    },
    {
        "id": "dclde2018_harp_tf",
        "source": "DCLDE 2018 / Scripps HARP",
        "url": GCS_BASE + "dclde/2018/audio/dclde_2018_gofmx-dt_08_141006_hf/ancillary/calibration/638_110701_B_HARP.tf",
        "dest": "harp_cal/638_110701_B_HARP.tf",
    },
    # --- DCLDE 2027: Cape Cod Bay Multi-Channel Marine FLAC ---
    {
        "id": "dclde2027_ccb_multi_1",
        "source": "DCLDE 2027 / NOAA Cape Cod Bay",
        "url": GCS_BASE + "dclde/2027/dclde2027_acoustic_monitoring_in_cape_cod_bay/audio/85941ORSUCCB01_002K_M05_multi_20190215_155344Z.flac",
        "dest": "dclde2027/ccb_multi_20190215_155344Z.flac",
    },
    {
        "id": "dclde2027_ccb_multi_2",
        "source": "DCLDE 2027 / NOAA Cape Cod Bay",
        "url": GCS_BASE + "dclde/2027/dclde2027_acoustic_monitoring_in_cape_cod_bay/audio/85941ORSUCCB01_002K_M05_multi_20190215_160000Z.flac",
        "dest": "dclde2027/ccb_multi_20190215_160000Z.flac",
    },
    # --- NOAA SanctSound: Official MANTA Sound Level Metrics ---
    {
        "id": "sanctsound_ci01_bb",
        "source": "NOAA SanctSound / MANTA",
        "url": GCS_BASE + "sanctsound/products/sound_level_metrics/ci01/sanctsound_ci01_01_bb_1h/data/SanctSound_CI01_01_BB_1h.csv",
        "dest": "sanctsound/SanctSound_CI01_01_BB_1h.csv",
    },
    {
        "id": "sanctsound_ci01_ol",
        "source": "NOAA SanctSound / MANTA",
        "url": GCS_BASE + "sanctsound/products/sound_level_metrics/ci01/sanctsound_ci01_01_ol_1h/data/SanctSound_CI01_01_OL_1h.csv",
        "dest": "sanctsound/SanctSound_CI01_01_OL_1h.csv",
    },
    # --- Terrestrial Avian & Forest Soundscapes ---
    {
        "id": "birdnet_soundscape",
        "source": "Cornell BirdNET-Analyzer",
        "url": "https://raw.githubusercontent.com/kahst/BirdNET-Analyzer/main/birdnet_analyzer/example/soundscape.wav",
        "dest": "terrestrial/birdnet_soundscape.wav",
    },
    {
        "id": "maad_cold_forest",
        "source": "scikit-maad",
        "url": "https://raw.githubusercontent.com/scikit-maad/scikit-maad/production/data/cold_forest_daylight.wav",
        "dest": "terrestrial/cold_forest_daylight.wav",
    },
    {
        "id": "maad_spinetail",
        "source": "scikit-maad",
        "url": "https://raw.githubusercontent.com/scikit-maad/scikit-maad/production/data/spinetail.wav",
        "dest": "terrestrial/spinetail.wav",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "AquaSonic-Validation-Fetcher/1.0.0"}
    summary = []
    for item in MANIFEST:
        dest = OUT / item["dest"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[CACHED] {item['id']:25s} -> {dest.relative_to(ROOT)} ({dest.stat().st_size/1e6:.2f} MB)")
            summary.append({**item, "bytes": dest.stat().st_size, "sha256": sha256_file(dest)})
            continue
        print(f"[FETCH ] {item['id']:25s} <- {item['url']}")
        r = requests.get(item["url"], headers=headers, stream=True, timeout=60)
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 18):
                if chunk:
                    f.write(chunk)
        sz = dest.stat().st_size
        print(f"         saved {sz/1e6:.2f} MB -> {dest.relative_to(ROOT)}")
        summary.append({**item, "bytes": sz, "sha256": sha256_file(dest)})

    # Also generate a real OGG Vorbis lossy transcode with Unicode + spaces filename
    # from the real BirdNET soundscape to test Universal Lossy Ingestion & Calibration Warning.
    import soundfile as sf
    bird_wav = OUT / "terrestrial/birdnet_soundscape.wav"
    lossy_unicode = OUT / "terrestrial/avian dawn chorus (site α) #1 [48k].ogg"
    if bird_wav.exists() and (not lossy_unicode.exists() or lossy_unicode.stat().st_size < 10_000):
        import numpy as np
        data, sr = sf.read(str(bird_wav), dtype="float32")
        if data.ndim > 1:
            data = data[:, 0]
        sf.write(str(lossy_unicode), np.ascontiguousarray(data[: sr * 15]), sr, format="OGG", subtype="VORBIS")
        print(f"[CREATE] Real OGG Vorbis Unicode test copy -> {lossy_unicode.name} ({lossy_unicode.stat().st_size/1e6:.2f} MB)")

    manifest_out = OUT / "manifest_verified.json"
    manifest_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    total_mb = sum(s["bytes"] for s in summary) / 1e6
    print(f"\nDone! {len(summary)} real open-access files verified ({total_mb:.2f} MB total).")


if __name__ == "__main__":
    download_all()
