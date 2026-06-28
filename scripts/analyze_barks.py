import numpy as np
import os
import glob
import warnings
from datetime import datetime

# Suppress warnings that happen when numpy tries to average an array of all NaNs
warnings.filterwarnings(action='ignore', message='Mean of empty slice')

def analyze_audio_features(file_path):
    """Analyzes a single file and returns the formatted report as a string."""
    filename = os.path.basename(file_path)
    data = np.load(file_path)
    
    # --- 1. Extract and Clean Data ---
    pitch = data['pitch']
    valid_pitch = pitch[~np.isnan(pitch)] 
    
    intensity = data['intensity']
    hnr = data['hnr']
    f1 = data['f1']
    
    # --- 2. Calculate Statistics ---
    if len(valid_pitch) > 0:
        pitch_mean = np.nanmean(valid_pitch)
        pitch_max = np.nanmax(valid_pitch)
        voiced_percentage = (len(valid_pitch) / len(pitch)) * 100
    else:
        pitch_mean, pitch_max, voiced_percentage = 0, 0, 0
        
    int_max = np.nanmax(intensity)
    hnr_mean = np.nanmean(hnr)
    f1_mean = np.nanmean(f1)
    
    # --- 3. Generate Bioacoustic Insights ---
    if hnr_mean < -10:
        sound_type = "Highly broadband/noisy (Likely a rough growl, harsh bark, or heavy breathing)"
    elif hnr_mean < 0:
        sound_type = "Mixed tonality (Likely a standard bark)"
    else:
        sound_type = "Highly tonal (Likely a whine, howl, or yelp)"
        
    # --- 4. Build the Report Text ---
    # We use a list to gather all the lines of text, then join them together at the end
    report = []
    report.append(f"\n{'='*50}")
    report.append(f" BIOACOUSTIC ANALYSIS REPORT: {filename}")
    report.append(f"{'='*50}")
    
    report.append("\n[ SPECTROGRAM ]")
    report.append(f"Matrix Shape:   {data['spectrogram'].shape} (Frequency bands x Time slices)")
    
    report.append("\n[ PITCH (F0) & TONALITY ]")
    if voiced_percentage > 0:
        report.append(f"Average Pitch:  {pitch_mean:.1f} Hz")
        report.append(f"Peak Pitch:     {pitch_max:.1f} Hz")
        report.append(f"Voiced Frames:  {voiced_percentage:.1f}%")
    else:
        report.append("Pitch:          No clear pitch detected (Unvoiced sound).")
        
    report.append(f"Harmonicity:    {hnr_mean:.1f} HNR")
    report.append(f"Classification: {sound_type}")
    
    report.append("\n[ INTENSITY (LOUDNESS) ]")
    report.append(f"Peak Volume:    {int_max:.1f} dB")
    
    report.append("\n[ FORMANT (VOCAL TRACT) ]")
    report.append(f"Average F1:     {f1_mean:.1f} Hz")
    report.append(f"{'='*50}\n")
    
    data.close()
    
    # Combine all the lines into one single text block separated by newlines
    return "\n".join(report)

# --- Main Script Logic ---
folder_path = r"X:\Internship\Praat\data\extracted_features"
output_file = r"X:\Internship\Praat\data\batch_analysis_report.txt"
npz_files = glob.glob(os.path.join(folder_path, "*.npz"))

if not npz_files:
    print(f"No .npz files found in {folder_path}.")
else:
    print(f"Found {len(npz_files)} files. Generating batch report...\n")
    
    # Open the text file in 'w' (write) mode. This will overwrite the old report each time you run it.
    with open(output_file, 'w') as file:
        # Write a header for the whole document
        file.write("BATCH BIOACOUSTICS REPORT\n")
        file.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        file.write(f"Total files analyzed: {len(npz_files)}\n")
        
        # Loop through every single .npz file
        for file_path in npz_files:
            # Generate the text block for this specific file
            file_report = analyze_audio_features(file_path)
            
            # Print it to the terminal so you can watch the progress
            print(file_report)
            
            # Write it into the text file
            file.write(file_report + "\n")
            
    print(f"\nAll done! Full report saved to: {output_file}")