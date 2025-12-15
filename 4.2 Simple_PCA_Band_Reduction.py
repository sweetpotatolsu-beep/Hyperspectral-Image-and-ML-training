# Core libraries
import numpy as np          # Numerical computations
import pandas as pd         # Data manipulation and Excel handling
import os                   # File system operations
from sklearn.decomposition import PCA  # Principal Component Analysis
from sklearn.preprocessing import StandardScaler  # Data normalization
import matplotlib.pyplot as plt  # Plotting and visualization
import pickle               # Model serialization
# PCA configuration class
class SimplePCAConfig:
    """Configuration class for PCA-based hyperspectral dimensionality reduction."""
    def __init__(self):
        # File paths and directory structure
        self.excel_file = r"D:\All Images\All Images 7-14-25.xlsx"
        self.input_image_dir = r"D:\All Images\Combined Masked RT Files"
        self.output_image_dir = r"D:\All Images\PCA_Reduced_Images"
        self.results_dir = r"D:\All Images\PCA_Results"
        
        # PCA parameters
        self.n_components = 50
        self.variance_threshold = 0.975
        self.min_components = 5
        self.standardize = True
        
        # Pixel filtering parameters
        self.skip_masked_pixels = True
        self.mask_threshold = 0.01
        self.zero_threshold = 1e-6
        self.min_valid_bands = 10
        
        # Initialize directories
        os.makedirs(self.output_image_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        print(f"PCA configuration initialized - target variance: {self.variance_threshold*100}%")

def detect_masked_pixels(image, config):
    """Identify masked or background pixels in hyperspectral image data."""
    height, width, bands = image.shape
    pixels = image.reshape(-1, bands)
    
    valid_mask = np.ones(pixels.shape[0], dtype=bool)
    
    if config.skip_masked_pixels:
        # Multiple validation criteria for robust pixel filtering (quality assessment)
        
        # Criterion 1: Exclude pixels with near-zero total reflectance (background detection)
        pixel_sums = np.sum(np.abs(pixels), axis=1)
        zero_mask = pixel_sums > config.zero_threshold
        
        # Criterion 2: Exclude pixels with insufficient valid spectral bands (data completeness)
        non_zero_bands = np.sum(np.abs(pixels) > config.mask_threshold, axis=1)
        band_mask = non_zero_bands >= config.min_valid_bands
        
        # Criterion 3: Exclude pixels with extremely low spectral variance 
        pixel_variance = np.var(pixels, axis=1)
        variance_mask = pixel_variance > (config.mask_threshold / 10)
        
        # Combine all quality criteria for comprehensive filtering
        valid_mask = zero_mask & band_mask & variance_mask
        
        print(f"    Masking results - Zero: {np.sum(zero_mask)}, Bands: {np.sum(band_mask)}, "
              f"Variance: {np.sum(variance_mask)}, Final: {np.sum(valid_mask)}")
    
    return valid_mask

def filter_valid_pixels(pixels, config):
    """Remove masked or invalid pixels from pixel array for PCA processing."""
    if not config.skip_masked_pixels:
        return pixels
    
    # Apply pixel quality filtering (data cleaning phase)
    valid_mask = detect_masked_pixels(pixels.reshape(1, -1, pixels.shape[1]), config)
    valid_pixels = pixels[valid_mask]
    
    print(f"  Pixel filtering: {len(pixels)} -> {len(valid_pixels)} "
          f"({len(valid_pixels)/len(pixels)*100:.1f}% retained)")
    
    return valid_pixels

def load_and_sample_data(config, sample_ratio=0.1):
    """Load hyperspectral dataset and sample pixels for PCA model fitting."""
    print("Loading hyperspectrl dataset for PCA analysis...")
    
    # Load image metadata from Excel file (metadata loading)
    df = pd.read_excel(config.excel_file)
    print(f"Loaded metadata for {len(df)} images")
    
    # Collect valid image file paths (file validation)
    image_paths = []
    valid_files = []
    
    for _, row in df.iterrows():
        file_name = row['image_name']
        file_path = os.path.join(config.input_image_dir, f'{file_name}.npy')
        if os.path.exists(file_path):
            image_paths.append(file_path)
            valid_files.append(file_name)
        else:
            print(f"  Warning: Image not found - {file_name}")
    
    print(f"Found {len(image_paths)} valid hyperspectral images")
    
    # Determine image dimensions from first valid image (dimension analysis)
    sample_image = np.load(image_paths[0])
    height, width, bands = sample_image.shape
    print(f"Image dimensions: {height}x{width} pixels, {bands} spectral bands")
    
    # Sample representative pixels for PCA training (data sampling phase)
    print(f"Sampling {sample_ratio:.1%} of pixels for PCA model training...")
    
    if config.skip_masked_pixels:
        print("Will skip masked/background pixels during sampling...")
    
    sampled_pixels = []
    total_original_pixels = 0
    total_valid_pixels = 0
    
    num_sample_images = max(1, len(image_paths) // 5)  # Use every 5th image
    sample_images = image_paths[::len(image_paths)//num_sample_images]
    
    for img_path in sample_images:
        image = np.load(img_path).astype(np.float32)
        pixels = image.reshape(-1, bands)
        total_original_pixels += len(pixels)
        
        # Filter out masked pixels if enabled
        if config.skip_masked_pixels:
            valid_mask = detect_masked_pixels(image, config)
            valid_pixels = pixels[valid_mask]
            total_valid_pixels += len(valid_pixels)
            
            if len(valid_pixels) == 0:
                print(f"  Warning: No valid pixels found in {img_path}")
                continue
            
            # Sample from valid pixels only
            num_sample_pixels = int(len(valid_pixels) * sample_ratio)
            if num_sample_pixels > 0:
                sample_indices = np.random.choice(len(valid_pixels), num_sample_pixels, replace=False)
                sampled_pixels.append(valid_pixels[sample_indices])
        else:
            # Sample from all pixels (original behavior)
            total_valid_pixels += len(pixels)
            num_sample_pixels = int(len(pixels) * sample_ratio)
            if num_sample_pixels > 0:
                sample_indices = np.random.choice(len(pixels), num_sample_pixels, replace=False)
                sampled_pixels.append(pixels[sample_indices])
    
    # Combine all sampled pixels
    if len(sampled_pixels) == 0:
        raise ValueError("No valid pixels found for PCA fitting! Check your masking parameters.")
    
    spectral_data = np.vstack(sampled_pixels)
    
    print(f"Sampling results:")
    print(f"  Total original pixels: {total_original_pixels:,}")
    print(f"  Total valid pixels: {total_valid_pixels:,} ({total_valid_pixels/total_original_pixels*100:.1f}%)")
    print(f"  Sampled pixels for PCA: {spectral_data.shape[0]:,}")
    print(f"  Final spectral data shape: {spectral_data.shape}")
    
    return image_paths, valid_files, spectral_data, (height, width, bands)

def fit_pca_model(spectral_data, config):
    """Fit PCA model on sampled spectral data"""
    print("Fitting PCA model...")
    
    # Standardize data if requested
    scaler = None
    if config.standardize:
        print("Standardizing spectral data...")
        scaler = StandardScaler()
        spectral_data_scaled = scaler.fit_transform(spectral_data)
    else:
        spectral_data_scaled = spectral_data
    
    # Fit PCA with all possible components first to analyze variance
    print("Analyzing variance explained by components...")
    full_pca = PCA()
    full_pca.fit(spectral_data_scaled)
    
    # Calculate cumulative variance
    cumulative_variance = np.cumsum(full_pca.explained_variance_ratio_)
    
    # Debug: Print variance analysis
    print(f"  First 10 components explain: {cumulative_variance[:10]}")
    print(f"  Variance threshold: {config.variance_threshold}")
    
    # Find optimal number of components
    components_for_threshold = np.argmax(cumulative_variance >= config.variance_threshold) + 1
    print(f"  Components for {config.variance_threshold:.1%} variance: {components_for_threshold}")
    
    # Use reasonable bounds for component selection
    # Ensure we have at least min_components and don't exceed n_components
    optimal_components = max(config.min_components, 
                           min(components_for_threshold, config.n_components, len(cumulative_variance)))
    
    # If the variance threshold gives us too few components, use a more reasonable number
    if optimal_components < config.min_components:
        optimal_components = min(config.n_components, max(config.min_components, len(cumulative_variance) // 4))
        print(f"  Adjusted to minimum reasonable components: {optimal_components}")
    
    print(f"  Selected optimal components: {optimal_components}")
    
    # Fit final PCA model
    final_pca = PCA(n_components=optimal_components)
    final_pca.fit(spectral_data_scaled)
    
    print(f"PCA Results:")
    print(f"  Original dimensions: {spectral_data.shape[1]} bands")
    print(f"  Optimal components: {optimal_components}")
    print(f"  Variance explained: {np.sum(final_pca.explained_variance_ratio_):.4f}")
    print(f"  Compression ratio: {spectral_data.shape[1] / optimal_components:.2f}x")
    
    return final_pca, scaler, full_pca.explained_variance_ratio_, cumulative_variance

def create_simple_plots(explained_variance_ratio, cumulative_variance, config):
    """Create simple PCA visualization plots"""
    print("Creating PCA visualizations...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Individual component variance
    plot1_components = min(50, len(explained_variance_ratio))
    x_axis_1 = range(1, plot1_components + 1)
    y_axis_1 = explained_variance_ratio[:plot1_components]
    axes[0].plot(x_axis_1, y_axis_1, 'bo-', markersize=3)
    axes[0].set_xlabel('Principal Component')
    axes[0].set_ylabel('Explained Variance Ratio')
    axes[0].set_title(f'Variance Explained per Component (First {plot1_components})')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Cumulative variance
    plot2_components = min(100, len(cumulative_variance))
    x_axis_2 = range(1, plot2_components + 1)
    y_axis_2 = cumulative_variance[:plot2_components]
    axes[1].plot(x_axis_2, y_axis_2, 'ro-', markersize=3)
    axes[1].axhline(y=config.variance_threshold, color='g', linestyle='--', 
                   label=f'{config.variance_threshold:.1%} Threshold')
    axes[1].set_xlabel('Principal Component')
    axes[1].set_ylabel('Cumulative Explained Variance')
    axes[1].set_title(f'Cumulative Variance Explained (First {plot2_components})')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Bar plot of top components
    top_n = min(20, len(explained_variance_ratio))
    x_axis_3 = range(1, top_n + 1)
    y_axis_3 = explained_variance_ratio[:top_n]
    axes[2].bar(x_axis_3, y_axis_3, alpha=0.7)
    axes[2].set_xlabel('Principal Component')
    axes[2].set_ylabel('Explained Variance Ratio')
    axes[2].set_title(f'Top {top_n} Principal Components')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.results_dir, 'PCA_Analysis_Simple.png'), 
               dpi=300, bbox_inches='tight')
    plt.show()

def transform_all_images(image_paths, valid_files, pca_model, scaler, original_shape, config):
    """Transform all images using fitted PCA model"""
    print("Transforming all images...")
    
    height, width, original_bands = original_shape
    reduced_bands = pca_model.n_components_
    
    transformation_info = []
    
    for i, (image_path, file_name) in enumerate(zip(image_paths, valid_files)):
        if i % 10 == 0:
            print(f"Processing image {i+1}/{len(image_paths)}: {file_name}")
        
        # Load image
        original_image = np.load(image_path).astype(np.float32)
        
        # Reshape to pixels
        pixels = original_image.reshape(-1, original_bands)
        
        # Handle masked pixels during transformation
        if config.skip_masked_pixels:
            # Identify masked pixels
            valid_mask = detect_masked_pixels(original_image, config)
            
            # Create output array initialized with zeros
            pixels_reduced = np.zeros((len(pixels), reduced_bands), dtype=np.float32)
            
            if np.any(valid_mask):
                # Transform only valid pixels
                valid_pixels = pixels[valid_mask]
                
                if scaler is not None:
                    valid_pixels_scaled = scaler.transform(valid_pixels)
                else:
                    valid_pixels_scaled = valid_pixels
                
                # Apply PCA transformation to valid pixels only
                valid_pixels_reduced = pca_model.transform(valid_pixels_scaled)
                
                # Place transformed pixels back in their original positions
                pixels_reduced[valid_mask] = valid_pixels_reduced
                
                # For masked pixels, leave them as zeros (they remain masked)
            
        else:
            # Transform all pixels (original behavior)
            if scaler is not None:
                pixels_scaled = scaler.transform(pixels)
            else:
                pixels_scaled = pixels
            
            pixels_reduced = pca_model.transform(pixels_scaled)
        
        # Reshape back to image
        reduced_image = pixels_reduced.reshape(height, width, reduced_bands)
        
        # Save reduced image
        output_path = os.path.join(config.output_image_dir, f'{file_name}.npy')
        np.save(output_path, reduced_image.astype(np.float32))
        
        # Track transformation
        transformation_info.append({
            'original_file': file_name,
            'original_bands': original_bands,
            'reduced_bands': reduced_bands,
            'compression_ratio': original_bands / reduced_bands,
            'output_file': f'{file_name}.npy'
        })
    
    return transformation_info

def save_results(pca_model, scaler, transformation_info, explained_variance_ratio, config):
    """Save PCA model and results"""
    print("Saving results...")
    
    # Save PCA model
    model_path = os.path.join(config.results_dir, 'pca_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump({'pca': pca_model, 'scaler': scaler}, f)
    
    # Save transformation info
    transform_df = pd.DataFrame(transformation_info)
    results_path = os.path.join(config.results_dir, 'pca_results.xlsx')
    
    # Create summary
    summary = {
        'Parameter': [
            'Original Bands', 'Reduced Bands', 'Compression Ratio', 
            'Variance Explained', 'Images Processed', 'PCA Model Path'
        ],
        'Value': [
            transformation_info[0]['original_bands'],
            transformation_info[0]['reduced_bands'],
            f"{transformation_info[0]['compression_ratio']:.2f}x",
            f"{np.sum(explained_variance_ratio):.4f}",
            len(transformation_info),
            model_path
        ]
    }
    summary_df = pd.DataFrame(summary)
    
    # Save to Excel
    with pd.ExcelWriter(results_path) as writer:
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        transform_df.to_excel(writer, sheet_name='File_Details', index=False)
        
        # Component analysis
        component_df = pd.DataFrame({
            'Component': range(1, len(explained_variance_ratio) + 1),
            'Variance_Explained': explained_variance_ratio,
            'Cumulative_Variance': np.cumsum(explained_variance_ratio)
        })
        component_df.to_excel(writer, sheet_name='Component_Analysis', index=False)
    
    print(f"\nResults saved to: {results_path}")
    print(f"PCA model saved to: {model_path}")
    print(f"Transformed images saved to: {config.output_image_dir}")
    
    # Print summary
    print("\n" + "="*50)
    print("PCA REDUCTION SUMMARY")
    print("="*50)
    print(f"Original bands: {transformation_info[0]['original_bands']}")
    print(f"Reduced bands: {transformation_info[0]['reduced_bands']}")
    print(f"Compression ratio: {transformation_info[0]['compression_ratio']:.2f}x")
    print(f"Variance explained: {np.sum(explained_variance_ratio):.4f}")
    print(f"Images processed: {len(transformation_info)}")
    print("="*50)

def main():
    """
    Main execution function for PCA-based hyperspectral band reduction pipeline.
    Orchestrates the complete dimensionality reduction workflow.
    """
    print("PCA Hyperspectral Band Reduction Pipeline")
    print("="*45)
    
    # Set random seed for reproducible results (research consistency)
    np.random.seed(42)
    
    # Initialize processing configuration (setup phase)
    config = SimplePCAConfig()
    
    try:
        # Phase 1: Data loading and sampling for PCA training (data preparation)
        print("\nPhase 1: Loading and sampling hyperspectral data...")
        image_paths, valid_files, spectral_data, shape_info = load_and_sample_data(config)
        
        # Phase 2: PCA model fitting and variance analysis (model training)
        print("\nPhase 2: Fitting PCA model to spectral data...")
        pca_model, scaler, explained_variance_ratio, cumulative_variance = fit_pca_model(
            spectral_data, config)
        
        # Phase 3: Generate analysis visualizations (results visualization)
        print("\nPhase 3: Creating variance analysis plots...")
        create_simple_plots(explained_variance_ratio, cumulative_variance, config)
        
        # Phase 4: Apply PCA transformation to all images (batch processing)
        print("\nPhase 4: Transforming all hyperspectral images...")
        transformation_info = transform_all_images(image_paths, valid_files, pca_model, 
                                                 scaler, shape_info, config)
        
        # Save models and results
        print("\nPhase 5: Saving PCA models and transformation results...")
        save_results(pca_model, scaler, transformation_info, explained_variance_ratio, config)
        
        print("\n" + "="*45)
        print("PCA spectral band reduction completed successfully!")
        print(f"Reduced from {shape_info['bands']} to {pca_model.n_components_} bands")
        print(f"Variance retained: {np.sum(explained_variance_ratio):.2%}")
        print("="*45)
        
    except Exception as e:
        print(f"\nError in PCA processing pipeline: {str(e)}")
        import traceback
        traceback.print_exc()

# Execute main pipeline
if __name__ == "__main__":
    main()
