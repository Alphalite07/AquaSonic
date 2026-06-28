
# Canine Bioacoustics Extraction Pipeline

An automated acoustic analysis pipeline for processing dog vocalizations (barks, growls, whines, and howls). This tool leverages the Praat acoustic engine via the `parselmouth` Python library to extract high-resolution auditory features, converting raw audio into machine-learning-ready matrices and human-readable datasets.

## 🚀 Features

The pipeline processes entire folders of audio files (`.wav`, `.mp3`, `.flac`) and automatically extracts:
- **Spectrograms:** High-frequency (up to 10,000 Hz) 2D matrices capturing canine harmonics.
- **Pitch (F0):** Fundamental frequency contours tuned for large and small dogs (50Hz - 2000Hz).
- **Intensity:** Amplitude and loudness contours.
- **Formants (F1-F3):** Vocal tract resonances using the Burg algorithm.
- **Harmonicity (HNR):** Harmonics-to-Noise Ratio to automatically classify tonal (whines) vs. broadband (growls/barks) vocalizations.

## 📂 Project Structure

```text
dog-bioacoustics-pipeline/
│
├── data/
│   ├── raw_audio/               # Drop your .wav files here
│   ├── extracted_features/      # Generated .npz matrices go here
│   ├── bioacoustics_dataset.csv # Generated statistics for Excel/Pandas
│   └── README_Data_Dictionary.md# Explains the CSV columns
│
├── scripts/
│   └── extract_features.py      # The main execution script
│
├── .gitignore
└── README.md

```

*(Note: The `data/` directory is ignored by Git to prevent uploading heavy audio and matrix files.)*

## ⚙️ Installation

1. Clone the repository:
```bash
git clone [https://github.com/Alphalite07/dog-bioacoustics-pipeline.git](https://github.com/Alphalite07/dog-bioacoustics-pipeline.git)
cd dog-bioacoustics-pipeline

```


2. Install the required dependencies. Note that the library is imported as `parselmouth` but installed as `praat-parselmouth`:
```bash
pip install praat-parselmouth numpy

```



## 💻 Usage

1. Place your audio files (e.g., `growl_01.wav`) into the `data/raw_audio/` directory.
2. Run the extraction script:
```bash
python scripts/extract_features.py

```



## 📊 Outputs

The script acts as an "omni-extractor", simultaneously generating two types of outputs:

**1. Machine Learning Matrices (`.npz`)**
Saved to `data/extracted_features/`, these compressed Numpy Zip archives contain the raw 2D spectrograms and 1D time-series arrays (pitch, formants, intensity) perfectly formatted for PyTorch or TensorFlow dataloaders.

**2. Statistical Dataset (`.csv`)**
Saved to `data/bioacoustics_dataset.csv`, this spreadsheet aggregates the peak and average measurements for every audio file. It includes a baseline algorithmic classification (e.g., Noisy vs. Tonal) based on the calculated Harmonics-to-Noise Ratio.
