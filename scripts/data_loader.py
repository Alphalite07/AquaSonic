import numpy as np
import os

def load_omni_data(file_path):
    """
    Loads an omni-extracted .npz file, cleans the arrays, 
    and returns them in a dictionary ready for ML processing.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find {file_path}")

    # Load the archive safely
    with np.load(file_path, allow_pickle=False) as data:
        # Extract the arrays
        spectrogram = data['spectrogram']
        pitch = data['pitch']
        intensity = data['intensity']
        f1 = data['f1']
        f2 = data['f2']
        f3 = data['f3']
        hnr = data['hnr']

    # 1. Clean the data (Replace NaNs with 0.0)
    clean_pitch = np.nan_to_num(pitch, nan=0.0)
    clean_f1 = np.nan_to_num(f1, nan=0.0)
    clean_f2 = np.nan_to_num(f2, nan=0.0)
    clean_f3 = np.nan_to_num(f3, nan=0.0)
    clean_hnr = np.nan_to_num(hnr, nan=0.0)

    # 2. Package it all up in a clean dictionary
    features = {
        "spectrogram": spectrogram,
        "pitch": clean_pitch,
        "intensity": intensity,
        "formants": np.vstack((clean_f1, clean_f2, clean_f3)), # Stack into a 2D matrix
        "hnr": clean_hnr
    }
    
    return features

# --- Testing the function ---
# This block only runs if you execute this specific file directly,
# it won't run if you import load_omni_data into another script later.
if __name__ == "__main__":
    # Test path - adjust filename to match an actual file you extracted
    test_file = r"X:\Internship\Praat\data\extracted_features\bark_001_omni.npz"
    
    try:
        extracted_data = load_omni_data(test_file)
        print("Successfully loaded data!")
        print(f"Spectrogram shape: {extracted_data['spectrogram'].shape}")
        print(f"Formants matrix shape: {extracted_data['formants'].shape}")
    except FileNotFoundError as e:
        print(e)