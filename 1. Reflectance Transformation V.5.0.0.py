import sys
import subprocess

# Check and install required packages
required_packages = [
    "numpy",
    "pandas", 
    "matplotlib",
    "scikit-image",
    "spectral"
]

for package in required_packages:
    try:
        __import__(package.replace("-", "_"))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage import exposure
from skimage.transform import resize
import os
import spectral.io.envi as envi

# Data paths and configuration
excel_file = r"D:\C_Blake_Images\Official test folder\Test excel.xlsx"
base_path = r"D:\C_Blake_Images\Ex 1"
output_dir = r"D:\C_Blake_Images\Official test folder\RT Images"
rgb_output_dir = r"D:\C_Blake_Images\Official test folder\RGB RT Images"

# Processing parameters
image_prefix = ""
image_extension = ".raw"
excel_column_name = "Image_Name"

os.makedirs(output_dir, exist_ok=True)
os.makedirs(rgb_output_dir, exist_ok=True)

# Load image metadata
try:
    df = pd.read_excel(excel_file)
    print(f"Loaded metadata for {len(df)} images")
except FileNotFoundError:
    print(f"Error: Could not find metadata file {excel_file}")
    exit()

def load_envi_data(raw_file, hdr_file):
    """Load hyperspectral data from ENVI format files."""
    try:
        print(f"Loading {os.path.basename(raw_file)}")
        img = envi.open(hdr_file, raw_file)
        data = img.load()
        print(f"Dimensions: {data.shape}")
        
        # Extract integration time for calibration
        integration_time = float(img.metadata.get('tint', 1))
        print(f"Integration time: {integration_time} ms")
        return data, integration_time
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None

def reflectance_transfer(data, white_ref, dark_ref, t2, t1, trim_bands=2):
    """Convert raw hyperspectral data to calibrated reflectance."""
    try:
        print("Computing reflectance transformation")
        
        # Apply integration time correction if needed
        if abs(t1 - t2) / max(t1, t2) > 0.01:
            print(f"Correcting integration time: {t1}ms → {t2}ms")
            data = data * (t2 / t1)
            print(f"Scaling factor: {t2/t1:.3f}")
        
        # Average reference data spatially if needed
        if white_ref.ndim == 3 and white_ref.shape[0] > 1 and white_ref.shape[1] > 1:
            white_ref_mean = np.mean(white_ref, axis=(0, 1))
            print("White reference averaged")
        else:
            white_ref_mean = white_ref
            
        if dark_ref.ndim == 3 and dark_ref.shape[0] > 1 and dark_ref.shape[1] > 1:
            dark_ref_mean = np.mean(dark_ref, axis=(0, 1))
            print("Dark reference averaged")
        else:
            dark_ref_mean = dark_ref
            
        # Calculate reflectance: R = (Sample - Dark) / (White - Dark)
        denominator = white_ref_mean - dark_ref_mean
        denominator = np.where(np.abs(denominator) < 1e-10, 1e-10, denominator)
        
        reflectance = (data - dark_ref_mean) / denominator
        
        # Clip to physically meaningful range
        reflectance = np.clip(reflectance, 0, 1.2)
        
        # Remove noisy edge bands
        if reflectance.shape[-1] > 2 * trim_bands:
            reflectance = reflectance[:, :, trim_bands:-trim_bands]
            print(f"Trimmed {trim_bands} edge bands")
        
        print(f"Reflectance range: [{np.nanmin(reflectance):.3f}, {np.nanmax(reflectance):.3f}]")
        return reflectance
        
    except Exception as e:
        print(f"Error in reflectance calculation: {e}")
        return None
def save_rgb_image(data, bands, output_path):
    """Generate and save RGB composite from hyperspectral data."""
    try:
        if max(bands) >= data.shape[2]:
            print(f"Error: Band {max(bands)} exceeds available bands ({data.shape[2]})")
            return False
            
        # Create RGB composite from selected bands
        rgb = np.stack([data[:, :, bands[i]] for i in range(3)], axis=-1)
        rgb = exposure.rescale_intensity(rgb, out_range=(0, 255))
        rgb_image = rgb.astype(np.uint8)
        
        # Resize to standard dimensions
        if rgb_image.shape[0] != 512 or rgb_image.shape[1] != 512:
            rgb_image = resize(rgb_image, (512, 512), preserve_range=True).astype(np.uint8)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.imsave(output_path, rgb_image)
        return True
        
    except Exception as e:
        print(f"Error saving RGB image: {e}")
        return False

# Process all images
print(f"Processing {len(df)} images...")

for index, row in df.iterrows():
    image_name = str(row[excel_column_name])
    print(f"\n[{index+1}/{len(df)}] Processing: {image_name}")
    
    # Build file paths
    image_folder = os.path.join(base_path, image_name, "capture")
    raw_file = os.path.join(image_folder, f"{image_name}.raw")
    hdr_file = os.path.join(image_folder, f"{image_name}.hdr")
    white_ref_raw = os.path.join(image_folder, f"WHITEREF_{image_name}.raw")
    white_ref_hdr = os.path.join(image_folder, f"WHITEREF_{image_name}.hdr")
    dark_ref_raw = os.path.join(image_folder, f"DARKREF_{image_name}.raw")
    dark_ref_hdr = os.path.join(image_folder, f"DARKREF_{image_name}.hdr")

    # Load data and references
    data, t_dataset = load_envi_data(raw_file, hdr_file)
    white_ref, t_white_ref = load_envi_data(white_ref_raw, white_ref_hdr)
    dark_ref_dataset, _ = load_envi_data(dark_ref_raw, dark_ref_hdr)

    # Process reflectance if all files loaded successfully
    if data is not None and white_ref is not None and dark_ref_dataset is not None:
        reflectance_data = reflectance_transfer(
            data, white_ref, dark_ref_dataset, t_white_ref, t_dataset, trim_bands=2
        )

        if reflectance_data is not None:
            reflectance_npy_file = os.path.join(output_dir, f"{image_name}.npy")
            rgb_image_file = os.path.join(rgb_output_dir, f"{image_name}.png")

            try:
                # Save reflectance data
                print(f"Saving: {os.path.basename(reflectance_npy_file)}")
                np.save(reflectance_npy_file, reflectance_data)
                
                # Generate RGB composite for visualization
                if save_rgb_image(reflectance_data, bands=[70, 53, 19], output_path=rgb_image_file):
                    print(f"RGB saved: {os.path.basename(rgb_image_file)}")
                    
                print(f"Completed: {image_name}")
                
            except Exception as e:
                print(f"Error saving data: {e}")
    else:
        print(f"Missing data files for {image_name}")

print(f"\nProcessing complete!")
print(f"Reflectance data: {output_dir}")
print(f"RGB images: {rgb_output_dir}")