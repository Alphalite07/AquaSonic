# AquaSonic — Architecture Decision Record (ADR), Legacy Rationale & Limitations Registry

**Project:** AquaSonic (`Alphalite07/AquaSonic`)  
**Target Platforms:** Windows (x86_64/ARM64), macOS (Apple Silicon & Intel Universal), Linux (x86_64/ARM64)  
**Mission:** A MATLAB-independent, cross-platform, native desktop Acoustics Workstation uniting Scripps **Triton**, Cornell **Raven Pro / Expedition / Intelligence / BirdNET**, **PAMGuard**, and **Sonic Visualiser**—with universal audio ingestion, verified ISO 18405 / Triton physics, built-in AI inference & training, and zero silent errors.

---

## 1. Why AquaSonic Is Architected Differently From Python Prototypes

Python bioacoustics tools (including `Bioacoustics-Suite` and `Animal-Classifier`) are ideal for rapid research scripting and PyTorch experimentation, but suffer structural bottlenecks when distributed as general-purpose acoustics workstation software to non-programmer colleagues:

1. **Memory Overhead & GC Stutter:** Python object graphs + NumPy copies routinely consume 400 MB–2+ GB on multi-hour files. AquaSonic operates on bounded paged buffers (~60–120 MB RAM even on 50 GB recordings).
2. **GIL & UI Blocking:** Simultaneous audio playback, scrolling spectrograms, and background LTSA/AI computation contend on Python's Global Interpreter Lock unless isolated across complex multiprocessing pools. Rust's fearless concurrency (`rayon` + lock-free channels) keeps the UI locked at 60–120 FPS.
3. **Standalone Distribution Friction:** Freezing PyQt + PyTorch + CUDA + SciPy into Windows/macOS/Linux installers produces brittle DLL conflicts across user machines. AquaSonic compiles to native OS binaries with deterministic GPU fallback (`wgpu` + `ort`).

---

## 2. Core Technology Decisions ("Why X Instead of Y")

| Subsystem | Chosen | Rejected Alternatives | Engineering Rationale |
| :--- | :--- | :--- | :--- |
| **Core Language** | **Rust** | MATLAB, Python, Java, C++ | Eliminates MATLAB MCR dependency (~2 GB closed runtime), Java GC pauses (PAMGuard/Raven), Python GIL/RAM bloat, and C++ CMake/memory-safety drag. Guarantees memory safety across untrusted/corrupt binary headers. |
| **Desktop GUI & Plots** | **`egui` (`eframe`) + `wgpu`** | Electron, Tauri, Qt/C++, PySide6 | Pure Rust single toolchain. GPU fragment shaders apply brightness, contrast, dB floor/ceiling, colormaps, and 3D waterfall meshes on Metal / DX12 / Vulkan at 60–120 FPS with **zero FFT recomputation** on slider drag. |
| **Audio Ingestion** | **Custom Native RIFF/RF64/XWAV/XFLAC/LTSA + `Symphonia` (+ Bundled FFmpeg Sidecar Fallback)** | `hound`-only, `libsndfile`, FFmpeg-only | `hound` only reads simple WAVs. `libsndfile` lacks MP3/AAC/XWAV/XFLAC and adds C DLL friction. Native RIFF/RF64/XWAV gives O(1) 64-bit random access and lossless raw integer counts for Triton `.tf` parity; `Symphonia` decodes 15+ standard codecs in pure Rust; bundled FFmpeg handles exotic/video files within our generous 500 MB release budget. |
| **DSP Precision** | **`f64` Computation → `f32` GPU/Cache** | All `f32`, All `int8` | Double precision (`f64`) prevents catastrophic cancellation in steep low-frequency IIR filters (e.g., 10 Hz high-pass at 200 kHz) and long `SEL` integrations; `f32` GPU textures halve VRAM with zero visible quantization error. |
| **AI Inference** | **`ort` (ONNX Runtime)** | Bundled `libtorch` (PyTorch C++) | Standard interchange format for BirdNET v2.4+, Perch, Triton `NNet`, and custom PyTorch/Keras exports. Accelerates natively on DirectML (Windows any GPU), CoreML (macOS), CUDA, and AVX2/NEON CPU. |
| **In-App AI Training** | **Native Rust `burn` (`wgpu` GPU + `ndarray` CPU) + PyTorch Cloud Recipe Exporter** | Requiring user Python + CUDA setup | Trains Raven-Intelligence-style **Agile Few-Shot MLPs** on frozen embeddings in 2–10 s on CPU, and trains full **Custom Spectrogram CNNs/ResNets** on *any* laptop GPU via `wgpu` (no CUDA toolkit install). Power users can still export a 1-click PyTorch recipe for HPC clusters and drag the `.onnx` back in. |
| **Project Storage** | **SQLite + Binary Cache + HNSW Vector Index** | Flat CSV/JSON, Full Audio in DB | Adopted from PAMGuard's dual-storage architecture: ACID crash-safe SQL queries over millions of detections/annotations, paired with memory-mapped binary waveform mipmaps, FFT tiles, and 1024-dim AI embedding indices. |

---

## 3. Why Legacy Bioacoustics Software Did Things the Way They Did

1. **Triton's Raw ADC Counts & `hanning(N)` Window:**  
   Scripps `.tf` calibration files encode the ADC voltage-to-counts gain directly in `dB re µPa²/counts²`, and legacy MATLAB `hanning(N)` omits zero endpoints (unlike `hann(N)`). **AquaSonic preserves exact Triton Parity Mode** (`raw counts` + `hanning_matlab(N)` + linear-power Welch averaging) so published figures match historical MATLAB Triton to `< 1e-5 dB`, while also providing explicit modern **ISO 18405 / ISO 1683** calibration (`V_peak + S_h + G`).
2. **Triton's Binary `.ltsa` v4 (`int8` + 32-bit offsets):**  
   Designed in the mid-2000s to compress multi-month HARP archives onto small disks (`int8` dB bins = 1 byte/bin). However, `uint32` byte offsets fail past 4 GB and `int8` introduces ±0.5 dB quantization. **AquaSonic reads/writes 100% byte-compatible `.ltsa` v3/v4** *and* introduces **`.ltsa64`** (64-bit offsets, unlimited raw files, lossless `f32` dB precision).
3. **Triton's Magic-Byte File Sniffing (`audio_file_kind.m`):**  
   In marine archives, renamed `.wav` files often hide `harp` chunks, `.flac` files hide preserved XWAV headers, and `.ltsa.wav` files are not audio at all. **AquaSonic never classifies by file extension or crashes on arbitrary filenames.**
4. **Raven Pro's Paged Sound Windows (and Why Filters Were Disabled):**  
   Raven Pro avoided JVM out-of-memory crashes by loading one page at a time, but filtering a raw page caused boundary ringing. **AquaSonic implements Halo-Padded Overlap-Save Paging**, automatically reading edge guard samples before/after the visible window, applying zero-phase `filtfilt`, and trimming the halo—enabling seamless real-time filtering on 50+ GB paged files.
5. **PAMGuard's Crash-Log Guard & OfflineDataMap:**  
   Long PAM runs cannot afford silent failures. **AquaSonic implements a docked in-app Diagnostics Console**, byte-offset typed errors, persistent log files, a global panic hook with native crash dialogs, and startup crash-recovery inspection.

---

## 4. Known Technical Limitations & Engineering Mitigations

| # | Limitation | Root Cause | Can It Be Overcome? & Concrete Mitigation |
| :- | :--- | :--- | :--- |
| **1** | **BirdNET cannot detect ultrasonic calls (>24 kHz)** (dolphins, porpoises, beaked whales, bats) or infrasound (<50 Hz). | BirdNET resamples input to 48 kHz (0–15 kHz usable bandwidth) in fixed 3 s windows. | **YES.** (a) Optional frequency-shift/time-expansion preprocessor for BirdNET, AND (b) Built-in **Custom Multi-Band Spectrogram CNN Trainer (`burn`) + `SPICE` Click Detector** supporting 10 Hz–1 MHz arbitrary sample rates and custom window durations. |
| **2** | **In-app `burn` trainer is not meant for training 1B+ parameter foundation transformers from scratch on a laptop.** | Consumer laptops lack 24–80 GB VRAM and Rust lacks HuggingFace's full pretrained transformer hub. | **YES.** (a) **Agile Modeling** trains a custom classifier over frozen ONNX embeddings (BirdNET/Perch) in seconds on CPU, AND (b) 1-click **PyTorch Training Recipe Export** enables cloud/HPC fine-tuning whose resulting `.onnx` loads natively in AquaSonic. |
| **3** | **Lossy codecs (MP3, AAC, OGG, Opus) cannot yield publication-valid absolute ISO 18405 SPL.** | Psychoacoustic compression strips masked spectral energy and loses raw ADC integer scaling. | **YES (via strict integrity guards).** Lossy inputs trigger a prominent **Calibration Integrity Warning** (`Relative dB FS only`) in the UI, Console, and exported reports so invalid physical SPL values are never published silently. |
| **4** | **VBR MP3 / AAC / OGG lack native O(1) sample-exact seeking.** | Variable-length compressed packets have encoder priming delays. | **YES.** Background **Seek-Index Builder** scans frame timestamps on open (~0.3 s per audio hour) into an in-memory/disk seek table paired with a bounded PCM page ring, achieving sample-accurate scrubbing without full-file RAM decode. |
| **5** | **Cross-platform GPU driver diversity (DX12 / Metal / Vulkan / older lab PCs without GPUs).** | University and shipboard computers often run outdated drivers or Remote Desktop without hardware 3D. | **YES.** Automatic fallback ladder in both `wgpu` and `ort`: `Native GPU (DX12/Metal/Vulkan/DirectML/CoreML/CUDA)` → `Multi-core SIMD CPU (AVX2/NEON)` → `Software Rasterizer (WARP/llvmpipe)`, logged explicitly in the Console. |
| **6** | **Legacy MATLAB `.m` Remoras cannot execute without MATLAB.** | Remoras depend on proprietary MATLAB toolboxes and global Handle Graphics state. | **YES.** Native Rust ports of high-demand Remoras (`Logger`, `Soundscape-Metrics`, `SPICE-Detector`, `Ship-Detector`, `BatchLTSA`, `ClusterTool`, `NNet` via ONNX) + a clean **External Plugin API (JSON-RPC subprocess / WebAssembly)** for custom Python/R/Rust user plugins. |
| **7** | **Legacy `.ltsa` v4 overflows at 4 GB data size or 65,535 raw files.** | Fixed `uint32` offsets and `uint16` counters in Triton's v4 binary spec. | **YES.** Pre-flight size check warns in the Console and offers automatic multi-volume `.ltsa` v4 splitting OR lossless 64-bit **`.ltsa64`** output. |
| **8** | **Ultrasonic (>20 kHz) and infrasonic (<20 Hz) recordings are inaudible on standard OS audio hardware.** | Human hearing (20 Hz–20 kHz) and consumer DAC caps (48–192 kHz). | **YES.** Real-time playback resampler + **Time-Expansion / Speed Scaling (0.05x–20x) + Heterodyne Mixer** inside `aquasonic-audio`. |
| **9** | **Standalone installer size grows to 150–450 MB when bundling ONNX Runtime + BirdNET/Perch + FFmpeg.** | Pre-trained neural network weights + multimedia codecs are large binary payloads. | **YES (and explicitly acceptable within our 500 MB budget).** Ship two release variants from CI: **AquaSonic Full Offline (~200–450 MB, batteries included)** and **AquaSonic Lite (~30 MB, on-demand model downloads)**. |
| **10** | **Few-shot Active Learning can overfit to recording-site background noise ("Clever Hans" bias).** | Random clip splits leak adjacent frames from the same deployment between train and validation sets. | **YES.** Enforce **Deployment/File-Grouped Train/Validation Splits**, mandatory negative/ambient hard-mining, SpecAugment + ambient noise injection, and explicit out-of-distribution warnings in training reports. |
| **11** | **Immediate-mode `egui` lacks native HTML/CSS print layout engines.** | `egui` excels at 60–120 FPS interactive scientific canvases rather than paginated print layout. | **YES.** Use virtualized tables (`egui_extras::TableBuilder`) for 1M+ SQLite rows and off-screen Rust document generators (`printpdf`/`typst` + `rust_xlsxwriter`) for publication-grade PDF and Excel reports. |
| **12** | **Unsigned desktop binaries trigger Windows SmartScreen / macOS Gatekeeper prompts.** | OS security policies require paid Apple Developer / EV Code Signing certificates. | **YES.** Automated GitHub Actions cross-platform release pipelines with optional signing hooks + clear documentation for institutional IT whitelisting / first-run verification. |
