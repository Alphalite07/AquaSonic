import numpy as np
import os
import glob

# 1. Look in the extracted_features directory
folder_path = r"X:\Internship\Praat\data\extracted_features"
npz_files = glob.glob(os.path.join(folder_path, "*.npz"))

# 2. Check if any files actually exist there
if not npz_files:
    print(f"No .npz files found in {folder_path}.")
    print("You might need to run the extraction script first!")
else:
    # 3. Grab the first file it finds
    file_path = npz_files[0]
    filename = os.path.basename(file_path)
    print(f"Opening: {filename}\n")
    
    # 4. Load and read the archive
    data = np.load(file_path)
    print("Arrays in this file:", data.files)
    
    print("\nRaw Pitch Data (First 50 values):")
    # Only printing the first 50 values so it doesn't flood your terminal
    print(data['pitch'][:50])
    
    data.close()