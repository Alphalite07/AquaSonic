# AquaSonic — Colleague Quick-Start Guide (No MATLAB Required!)

Welcome to **AquaSonic** — a free, fast, standalone bioacoustics & marine acoustics workbench for **Windows, macOS, and Linux**. You do **not** need MATLAB, MATLAB Runtime, Python, or CUDA installed.

---

## 1. First-Time Launch (Windows / macOS / Linux)
* **Windows:** Unzip `AquaSonic-windows-x86_64.zip` and double-click **`aquasonic-gui.exe`**.  
  *(If Windows SmartScreen shows "Windows protected your PC" for an unsigned lab build: click **More info** → **Run anyway**.)*
* **macOS:** Extract `AquaSonic-macos-universal.tar.gz` and open **`AquaSonic.app`**.  
  *(If macOS Gatekeeper blocks an unsigned build: Right-click `AquaSonic.app` → **Open** → **Open**.)*
* **Linux:** Extract `AquaSonic-linux-x86_64.tar.gz` and run `./aquasonic-gui`.

---

## 2. Opening ANY Audio File (Any Format, Any Filename)
* Click **Open Audio / LTSA** in the top bar—or **drag and drop** any file straight onto the AquaSonic window:
  * **Marine / Scripps formats:** `.x.wav` (XWAV), `.x.flac`, `.ltsa`, `.ltsa64`, `.tf` (hydrophone transfer functions)
  * **Universal audio formats:** `.wav`, `RF64` (>4 GB WAV), `.flac`, `.mp3`, `.ogg`, `.aac`, `.m4a`, `.aiff`, `.caf`, `.mkv`
* Filenames can contain spaces, symbols, or anything—AquaSonic never crashes on filename date patterns.

---

## 3. Core Daily Workflows
1. **Browse & Zoom (Triton 4-Panel View):**
   * Click anywhere on the **LTSA Overview** at the top to jump the high-resolution Spectrogram & Waveform there.
   * Scroll the mouse wheel over the Spectrogram to zoom in/out; drag **Min dB / Max dB / Brightness / Contrast** in the left sidebar for instant GPU updates.
2. **Listen to Infrasonic Whales or Ultrasonic Dolphins/Bats:**
   * Click **▶ Play Window** in the top bar.
   * Set speed to **`10x`** to hear 20 Hz blue/fin whales, or **`0.1x`** (or toggle **`Het`** Heterodyne mixer) to hear 40–150 kHz dolphins and bats!
3. **Calibrate to Physical Units (ISO 18405 / Triton `.tf`):**
   * Drag a **`.tf`** file onto the window (or click **Load .tf**) for exact Scripps Triton calibration, OR open **Calibration** in the left sidebar to enter hydrophone/microphone Sensitivity ($S_h$), Gain ($G$), and $V_{\text{peak}}$.
4. **Annotate, Detect & Export:**
   * **Drag a box** directly on the Spectrogram to log a call, OR run **BLED**, **SPICE Click**, **Ship LTSA**, or **VAD** in the left sidebar.
   * Export results with 1 click to **Raven Pro TSV**, **Audacity Labels**, **Excel (`.xlsx`)**, **PDF Report**, **CSV**, **JSON**, or **SQLite**.
5. **Use AI Studio (BirdNET + Train Your Own AI!):**
   * Open the **AI Studio** tab to scan recordings with **BirdNET v2.4 ONNX** (with Latitude/Longitude/Week range filtering), search for acoustically similar calls, or **train your own custom AI classifier** right on your laptop from your Selection Table boxes!

---

## 4. If Anything Ever Goes Wrong (Zero Silent Errors!)
* Click the **`Console: X Err | Y Warn`** badge at the top-right to open the built-in **Diagnostics & Error Console**.
* Click **`Copy Full Error Report`** and paste it to your colleague/developer—it includes exact file paths, byte offsets, and hints.
* Even if an unexpected crash occurs, AquaSonic pops up an error window and saves a full report inside the **`aquasonic_logs/`** folder beside the app.