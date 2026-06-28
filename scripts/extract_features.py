import os
import glob
import numpy as np
import parselmouth
import csv
import warnings

# Suppress numpy empty array warnings
warnings.filterwarnings(action='ignore', message='Mean of empty slice')

# --- 1. Setup Directories ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "raw_audio")
NPZ_DIR = os.path.join(PROJECT_ROOT, "data", "extracted_features")
CSV_FILE = os.path.join(PROJECT_ROOT, "data", "bioacoustics_dataset.csv")
DICT_FILE = os.path.join(PROJECT_ROOT, "data", "README_Data_Dictionary.md")

os.makedirs(NPZ_DIR, exist_ok=True)

# --- 2. CSV Headers Setup ---
csv_headers = [
    "Filename", 
    "Classification", 
    "Avg_Pitch_Hz", 
    "Peak_Pitch_Hz", 
    "Voiced_Percentage", 
    "Peak_Intensity_dB", 
    "Avg_Harmonicity_HNR", 
    "Avg_F1_Hz"
]

# --- 3. Data Dictionary (For GitHub and Reference) ---
dictionary_content = """# Bioacoustics Dataset Dictionary

This document explains the acoustic features extracted into `bioacoustics_dataset.csv`.

| Column | Description |
| :--- | :--- |
| **Filename** | The original name of the analyzed audio file. |
| **Classification** | An automated guess at the sound type based on the Harmonics-to-Noise Ratio (HNR). |
| **Avg_Pitch_Hz** | The average fundamental frequency (F0). Higher numbers indicate higher-pitched sounds like whines. |
| **Peak_Pitch_Hz** | The absolute highest pitch hit during the vocalization. |
| **Voiced_Percentage** | What percentage of the audio clip contained a detectable, tonal pitch. (Growls are usually close to 0%). |
| **Peak_Intensity_dB** | The maximum loudness (amplitude) reached during the clip, measured in decibels. |
| **Avg_Harmonicity_HNR** | Harmonics-to-Noise Ratio. Negative numbers = broadband noise (harsh bark/growl). Positive numbers = clear tone (whine/howl). |
| **Avg_F1_Hz** | The first formant. Indicates the primary vocal tract resonance (often relates to mouth openness). |
"""

# Write the dictionary file
with open(DICT_FILE, 'w', encoding='utf-8') as f:
    f.write(dictionary_content)

# --- 4. Find Audio Files ---
audio_files = []
for ext in ["*.wav", "*.mp3", "*.flac"]:
    audio_files.extend(glob.glob(os.path.join(INPUT_DIR, ext)))

if not audio_files:
    print(f"No audio files found in {INPUT_DIR}.")
    exit()

print(f"Found {len(audio_files)} files. Running full automated pipeline...\n")

# Open CSV for writing
with open(CSV_FILE, 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(csv_headers)
    
    # --- 5. Process Every File ---
    for file_path in audio_files:
        filename = os.path.splitext(os.path.basename(file_path))[0]
        print(f"Processing: {filename}...")
        
        try:
            sound = parselmouth.Sound(file_path)
            
            # Extract Raw Arrays
            spectrogram = sound.to_spectrogram(window_length=0.03, maximum_frequency=10000).values 
            pitch = sound.to_pitch(pitch_floor=50.0, pitch_ceiling=2000.0).selected_array['frequency']
            pitch[pitch == 0] = np.nan
            intensity = sound.to_intensity(minimum_pitch=50.0).values.flatten()
            hnr = sound.to_harmonicity(time_step=0.01, minimum_pitch=50.0).values.flatten()
            
            formant = sound.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5000.0)
            times = formant.xs()
            f1 = np.array([formant.get_value_at_time(1, t) for t in times])
            f2 = np.array([formant.get_value_at_time(2, t) for t in times])
            f3 = np.array([formant.get_value_at_time(3, t) for t in times])
            
            # Save Raw Arrays to .npz for ML
            np.savez_compressed(
                os.path.join(NPZ_DIR, f"{filename}_omni.npz"), 
                spectrogram=spectrogram, pitch=pitch, intensity=intensity, f1=f1, f2=f2, f3=f3, hnr=hnr
            )
            
            # --- Calculate Statistics for Excel ---
            valid_pitch = pitch[~np.isnan(pitch)]
            if len(valid_pitch) > 0:
                pitch_mean = round(np.nanmean(valid_pitch), 2)
                pitch_max = round(np.nanmax(valid_pitch), 2)
                voiced_pct = round((len(valid_pitch) / len(pitch)) * 100, 2)
            else:
                pitch_mean, pitch_max, voiced_pct = 0.0, 0.0, 0.0
                
            int_max = round(np.nanmax(intensity), 2)
            hnr_mean = round(np.nanmean(hnr), 2)
            f1_mean = round(np.nanmean(f1), 2)
            
            # Classification Logic
            if hnr_mean < -10:
                sound_type = "Noisy/Growl"
            elif hnr_mean < 0:
                sound_type = "Mixed/Bark"
            else:
                sound_type = "Tonal/Whine"
                
            # Write Row to CSV
            writer.writerow([
                filename, sound_type, pitch_mean, pitch_max, 
                voiced_pct, int_max, hnr_mean, f1_mean
            ])
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")

print(f"\nPipeline Complete!")
print(f"1. Machine Learning Matrices saved in: data\\extracted_features\\")
print(f"2. Excel Dataset saved to:             data\\bioacoustics_dataset.csv")
print(f"3. GitHub Dictionary saved to:         data\\README_Data_Dictionary.md")