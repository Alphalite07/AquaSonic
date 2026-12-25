# Soniclet v1.0.0 (2027) — Quick-Start Guide (No MATLAB Needed!)

**Author:** Anbu Saravanan ([ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700)) | **DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296)

Welcome to **Soniclet v1.0.0** — a fast, standalone cross-platform bioacoustics and marine Passive Acoustic Monitoring (PAM) workstation for **Windows, macOS, Linux, and Live WebAssembly**. Powered by an 11-crate native **Rust** DSP/AI engine and a **Tauri v2 + React 19 + WebGL2 + React Flow** studio UI — zero MATLAB, zero MATLAB Runtime (MCR), zero Python, and zero CUDA setup required.

## 1. Launch
* **Live Browser (Zero Download):** Open **[https://alphalite07.github.io/Soniclet/](https://alphalite07.github.io/Soniclet/)** in Chrome, Edge, Firefox, or Safari.
* **Windows:** Unzip `Soniclet-v1.0.0-windows-x86_64.zip` and double-click **`Soniclet.exe`** *(SmartScreen: click **More info → Run anyway** on unsigned lab builds)*.
* **macOS:** Extract `Soniclet-macos-universal.tar.gz` and open **`Soniclet.app`** *(Gatekeeper: Right-click → **Open**)*.
* **Linux:** Extract `Soniclet-linux-x86_64.tar.gz` and run `./Soniclet`.

## 2. Open ANY Audio File (Any Format, Any Filename)
Click **Open** or **drag and drop** any file onto the window: `.x.wav`, `.x.flac`, `.wav`, `RF64` (>4 GB), SoundTrap `.sud`, Scripps HARP `.hrp`, `.flac`, `.mp3`, `.ogg`, `.aac`, `.m4a`, `.aiff`, `.ltsa`, `.ltsa64`, or `.tf` hydrophone calibration files. Arbitrary Unicode filenames and spaces always open cleanly via magic-byte container sniffing.

## 3. Configure Your Workspace in 5 Seconds
* **Choose a View from the Left Rail:** `Workspace` (**11 submodes**: `Spectrogram`, `LTSA`, `Multi-Line`, `Mel`, `Wavelet`, `Cepstrogram`, `3D Surface`, `Waveform`, `Welch PSD`, `Triton 4-Panel`, `Raven Pro`), `Flowchart` (React Flow visual DAG with **23 node kinds** & full Add/Edit/Delete/Duplicate/Bypass/Undo CRUD), `Click & DetEdit QA` (LabelVis + Sperm Whale IPI), `Soundscape & Diel` (L₅–L₉₅, MANTA HMS, Unbiased Median-Welch `+1.59 dB`, Reef Snap-Rate & Diel Ecology, 24h Diel Activity), `AI Studio` (ROCCA, BirdNET ONNX, Agile MLP, 2D CNN & PCA), `Live Capture` (Record/Save WAV/Open in Workspace), `Batch Queue` (9 operations), `Proof & References`, and `Tutorial`.
* **19 Detectors & Arabian Sea Species Presets:** Pick your regional species preset (*Indian Ocean Humpback Dolphin `Sousa plumbea`*, *Indo-Pacific Bottlenose `Tursiops aduncus`*, *Finless Porpoise `Neophocaena phocaenoides`*, *Arabian Sea Humpback Whale*, *Sri Lankan Blue Whale*, *Sperm Whale*, *Fish Chorus*) to auto-configure NFFT, frequency band, **2–200 kHz Snapping-Shrimp Cavitation Veto**, and detector chain in one click.
* **Pro Studio Ergonomics:** Press **`?`** for the 13-shortcut Keyboard Reference modal, **`Ctrl+K`** for the Command Palette, toggle **`A/B` Bypass (`B`)** to compare raw vs. filtered/denoised/shrimp-vetoed audio instantaneously, switch between **4 Studio Themes** (`Obsidian`, `Deep Ocean`, `Daylight`, `Night Watch`), save/load sessions (`.soniclet.json`), and adjust your RAM cache (`512 MB → 32 GB` on Desktop).

## 4. Reproducibility, Verification & Zero Silent Errors
* **Live 10-Check Self-Verification:** Open **Proof & References** and click **Run Live 10-Check Self-Test** (or run `soniclet-cli verify --pdf cert.pdf --json cert.json --bib refs.bib` using the bundled `soniclet-cli.exe` / `soniclet-cli` binary) to verify 10/10 double-precision physics, calibration, ROCCA, Shrimp Veto, Sperm IPI, 2D TDOA, and ONNX parity checks on your own hardware.
* **1-Click Journal Reproducibility Pack (`.zip`):** Bundle your active session parameters, detection tables, verification certificate, and **69** CrossRef/DataCite-verified BibTeX references into one archival `.zip` for Zenodo or Dryad.
* **Zero Silent Errors:** Open the bottom **Diagnostics Drawer** at any time to inspect structured warnings, lossy-codec calibration alerts, and byte-offset errors.
* **Deep-Dive Documentation (98/98 Passing Rust Tests & 12/12 Live 1-to-1 Cross-Tool Proofs):** Read the [Complete Tutorial PDF](Tutorial.pdf), [Verification Dossier PDF](Verification_Dossier.pdf), [Engineering Chronicle PDF](Engineering_Chronicle.pdf), or [1-to-1 Cross-Tool Proof Ledger](One_to_One_Cross_Tool_Proof.md) directly inside the embedded PDF viewer or externally.
