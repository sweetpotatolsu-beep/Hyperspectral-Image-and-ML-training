# Required package installation
import sys
import subprocess

required_packages = [
    "numpy",
    "pandas",
    "matplotlib",
    "scikit-image"
]

for package in required_packages:
    try:
        __import__(package.replace("-", "_"))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Core libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage import exposure
import os

# File paths and configuration
mean_reflectance_path = r"D:\C_Blake_Images\overall_mean_reflectance.npy"
excel_file = r"D:\C_Blake_Images\Official test folder\Test excel.xlsx"
image_dir = r"D:\C_Blake_Images\Official test folder\RT Images"
output_dir = r"D:\C_Blake_Images\Official test folder\Masked RT Images"
rgb_output_dir = r"D:\C_Blake_Images\Official test folder\Masked RGB Images"

# Processing parameters
threshold = 0.95
image_prefix = ""
image_extension = ".npy"
excel_column_name = "Image_Name"

# Load metadata file
try:
    df = pd.read_excel(excel_file)
    print(f"Loaded metadata for {len(df)} images")
except FileNotFoundError:
    print(f"Error: Could not find metadata file {excel_file}")
    exit()

# Load reference spectrum
try:
    mean_reflectance = np.load(mean_reflectance_path)
    print(f"Loaded reference spectrum with {len(mean_reflectance)} spectral bands")
except FileNotFoundError:
    print(f"Error: Could not find reference spectrum file {mean_reflectance_path}")
    exit()

# Initialize storage
masked_images = []
masked_rgb_images = []

# Masking functions
def create_rgb_composite(image, bands=[70, 53, 19]):
    """Generate RGB composite from hyperspectral image."""
    try:
        rgb = np.stack([image[:, :, bands[i]] for i in range(3)], axis=-1)
        rgb = exposure.rescale_intensity(rgb, out_range=(0, 255))
        return rgb.astype(np.uint8)
    except Exception as e:
        print(f"Error creating RGB composite: {e}")
        return None

def mask_pixels(image, mean_reflectance, threshold):
    """Create binary mask based on spectral correlation with reference spectrum."""
    try:
        if image.shape[-1] != mean_reflectance.shape[0]:
            raise ValueError(f"Spectral bands mismatch: image={image.shape[-1]}, reference={mean_reflectance.shape[0]}")
        
        mask = np.zeros(image.shape[:2], dtype=bool)
        
        for i in range(image.shape[0]):
            for j in range(image.shape[1]):
                pixel_reflectance = image[i, j, :]
                
                if pixel_reflectance.size == 0 or np.all(pixel_reflectance == 0):
                    continue
                
                normalized_pixel_reflectance = (
                    pixel_reflectance - pixel_reflectance.mean() + mean_reflectance.mean()
                )
                
                correlation = np.corrcoef(normalized_pixel_reflectance, mean_reflectance)[0, 1]
                if correlation >= threshold:
                    mask[i, j] = True
                    
        print(f"Mask created: {np.sum(mask)} pixels retained out of {mask.size} total")
        return mask
        
    except Exception as e:
        print(f"Error in pixel masking: {e}")
        return None

def apply_mask(image, mask):
    """Apply binary mask to image data."""
    try:
        masked_image = np.zeros_like(image)
        masked_image[mask] = image[mask]
        return masked_image
    except Exception as e:
        print(f"Error applying mask: {e}")
        return None

# Main processing loop
print(f"Starting correlation-based masking for {len(df)} images...")
print(f"Correlation threshold: {threshold}")

# Create output directories
os.makedirs(output_dir, exist_ok=True)
os.makedirs(rgb_output_dir, exist_ok=True)

processed_count = 0
failed_count = 0

for index, row in df.iterrows():
    image_name = row[excel_column_name]
    image_path = os.path.join(image_dir, image_prefix + str(image_name) + image_extension)
    
    print(f"\nProcessing image {index+1}/{len(df)}: {image_name}")
    
    # Load hyperspectral image
    try:
        image = np.load(image_path)
        print(f"Loaded image shape: {image.shape}")
    except FileNotFoundError:
        print(f"Error: Could not find image file {image_path}")
        failed_count += 1
        continue

    # Generate RGB composite
    rgb_image = create_rgb_composite(image)
    if rgb_image is None:
        print(f"Skipping {image_name} - RGB composite generation failed")
        failed_count += 1
        continue

    # Create correlation mask
    mask = mask_pixels(image, mean_reflectance, threshold)
    if mask is None:
        print(f"Skipping {image_name} - masking operation failed")
        failed_count += 1
        continue

    # Apply mask
    masked_image = apply_mask(image, mask)
    masked_rgb_image = apply_mask(rgb_image, mask)

    if masked_image is None or masked_rgb_image is None:
        print(f"Skipping {image_name} - mask application failed")
        failed_count += 1
        continue

    # Save processed images
    try:
        masked_npy_path = os.path.join(output_dir, image_name + image_extension)
        np.save(masked_npy_path, masked_image)
        
        masked_rgb_path = os.path.join(rgb_output_dir, image_name + ".png")
        plt.imsave(masked_rgb_path, masked_rgb_image)
        
        print(f"Saved masked data: {os.path.basename(masked_npy_path)}")
        processed_count += 1
        
    except Exception as e:
        print(f"Error saving masked data for {image_name}: {e}")
        failed_count += 1

# Processing summary
print(f"\nMasking completed!")
print(f"Successfully processed: {processed_count} images")
print(f"Failed: {failed_count} images")
print(f"Masked images saved to: {output_dir}")
print(f"Masked RGB composites saved to: {rgb_output_dir}")