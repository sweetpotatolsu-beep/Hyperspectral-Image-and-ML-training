
# Import all necessary libraries for deep learning and data processing (standard pytorch setup)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

import numpy as np
import pandas as pd
import os
import random
import time
import datetime
from collections import Counter

# Machine learning utilities for data splitting and evaluation (sklearn standard)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import sklearn.metrics as metrics

# Vision models and Excel reporting tools
import torchvision.transforms as transforms
import torchvision.models as models
import openpyxl
from openpyxl.chart import LineChart, Reference
import matplotlib.pyplot as plt


# Set random seed for reproducible results across different runs (research best practice)
RANDOM_SEED = 42

# Initialize all random number generators to ensure consistent results
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# Configure CUDA settings for reproducible GPU training (if GPU available)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)
    torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Data file paths - update these for different experiments (project-specific paths)
excel_file = r"F:\C_Blake_Images\Offical Model Train Dataset leaf only sweets.xlsx"
image_dir = r"F:\C_Blake_Images\PCA Transformed Images"  # PCA-compressed hyperspectral images
model_save_folder = r"F:\C_Blake_Images\Final Model sweets b1 leaf"
results_save_folder = r"F:\C_Blake_Images\Final Model sweets b1 leaf"

# Model configuration parameters (EfficientNet architecture choices)
model_name = "efficientnet_b1"  # Using B0 variant for balance of speed and accuracy
num_classes = 2                 # Binary classification: infected vs healthy
model_weights = None            # Training from scratch, no pretrained weights
image_size = (512, 512)         # Spatial resolution of input images
num_bands = 5                   # Number of PCA-reduced spectral bands

# Training hyperparameters (tuned through experimentation)
num_epochs = 500                # Maximum training epochs
batch_size = 16                 # Batch size - adjust based on GPU memory
learning_rate = 0.001           # Adam optimizer learning rate
weight_decay = 0.0001           # L2 regularization strength
validation_split = 0.3          # 30% of data held out for validation
shuffle = True                  # Randomize data order each epoch

# Training optimizations (performance and stability improvements)
data_augmentation = True        # Enable spatial/spectral augmentations
mixed_precision_training = True # Use mixed precision for faster training
gradient_clipping = True        # Prevent gradient explosion
clip_value = 1.0               # Gradient clipping threshold

random_seed = RANDOM_SEED

# Generate unique filenames with timestamp to avoid overwriting previous runs (file management)
now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
model_save_name = f"PCA_EfficientNet_{model_name}_Model_{now}.pth"
results_save_name = f"PCA_EfficientNet_{model_name}_Training_Results_{now}.xlsx"
combined_model_save_name = f"PCA_EfficientNet_{model_name}_Combined_Model_{now}.pth"

# Create output directories and set up file paths (initialization setup)
torch.manual_seed(random_seed)  # Extra seed setting for safety
np.random.seed(random_seed)
os.makedirs(model_save_folder, exist_ok=True)
os.makedirs(results_save_folder, exist_ok=True)
model_save_path = os.path.join(model_save_folder, model_save_name)
results_file_path = os.path.join(results_save_folder, results_save_name)
combined_model_save_path = os.path.join(model_save_folder, combined_model_save_name)

print("PCA EfficientNet Training")
print(f"Data: {image_dir}")
print(f"Model: {model_name}, Bands: {num_bands}")
print(f"Epochs: {num_epochs}, Batch size: {batch_size}")
print(f"Output: {model_save_folder}")



# Custom data augmentation class for hyperspectral images (adapted from standard computer vision)
class PCAAugmentation:
    def __init__(self, enable=True):
        self.enable = enable
        
    def __call__(self, image):
        if not self.enable:
            return image
            
        bands, height, width = image.shape
        # Handle both tensor and numpy inputs for flexibility
        if isinstance(image, torch.Tensor):
            img_np = image.numpy()
            was_tensor = True
        else:
            img_np = image
            was_tensor = False
        
        # Apply spatial transformations - these preserve spectral information (geometric augmentations)
        if random.random() > 0.5:  # 50% chance horizontal flip
            img_np = np.flip(img_np, axis=2)
        
        if random.random() > 0.5:  # 50% chance vertical flip
            img_np = np.flip(img_np, axis=1)
        
        if random.random() > 0.7:  # 30% chance rotation in 90-degree steps
            k = random.choice([1, 2, 3])  # 90, 180, or 270 degrees
            img_np = np.rot90(img_np, k, axes=(1, 2))
        
        # Add small amount of noise to simulate sensor variations (spectral augmentation)
        if random.random() > 1.0:  # 20% chance of noise addition
            noise_std = 0.01 * np.std(img_np)  # 1% of data standard deviation
            noise = np.random.normal(0, noise_std, img_np.shape)
            img_np = img_np + noise
        
        # Ensure contiguous memory layout for efficient processing
        img_np = np.array(img_np)
        
        # Convert back to original format
        if was_tensor:
            return torch.tensor(img_np, dtype=torch.float32)
        else:
            return img_np

# PyTorch Dataset class for loading PCA-reduced hyperspectral images (custom dataset implementation)
class PCAHyperspectralDataset(Dataset):
    def __init__(self, image_files, labels, image_size, augment=False):
        self.image_files = image_files  # List of .npy file paths
        self.labels = labels            # Corresponding integer labels
        self.image_size = image_size    # Target spatial dimensions
        self.augmentation = PCAAugmentation(enable=augment)
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load numpy array and convert to PyTorch format (data loading pipeline)
        image = np.load(self.image_files[idx])  # Shape: (H, W, bands)
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)  # Change to (bands, H, W)
        
        # Apply data augmentation if enabled during training
        image = self.augmentation(image)
        
        # Resize if necessary using bilinear interpolation (preprocessing step)
        if image.shape[1:] != self.image_size:
            image = torch.nn.functional.interpolate(
                image.unsqueeze(0),  # Add batch dimension temporarily
                size=self.image_size, 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0)  # Remove batch dimension
        
        # Convert label to tensor format expected by PyTorch
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label

# Modified EfficientNet for hyperspectral input - adapted from torchvision models (model architecture)
class PCAHyperspectralEfficientNet(nn.Module):
    def __init__(self, model_name, num_bands, num_classes):
        super(PCAHyperspectralEfficientNet, self).__init__()
        self.model_name = model_name
        self.num_bands = num_bands
        
        # Load base EfficientNet model - using different variants for comparison
        if model_name == "efficientnet_b0":
            self.backbone = models.efficientnet_b0(weights=model_weights)
        elif model_name == "efficientnet_b1":
            self.backbone = models.efficientnet_b1(weights=model_weights)
        elif model_name == "efficientnet_b2":
            self.backbone = models.efficientnet_b2(weights=model_weights)
        else:
            raise ValueError(f"Unsupported model variant: {model_name}")
        
        # Modify first conv layer to accept hyperspectral bands instead of RGB (architecture modification)
        original_first_layer = self.backbone.features[0][0]
        
        self.backbone.features[0][0] = nn.Conv2d(
            in_channels=num_bands,      # 5 PCA bands instead of 3 RGB channels
            out_channels=original_first_layer.out_channels,
            kernel_size=original_first_layer.kernel_size,
            stride=original_first_layer.stride,
            padding=original_first_layer.padding,
            bias=False
        )
        
        # Replace classifier head for our specific number of classes (classification head)
        num_features = self.backbone.classifier[1].in_features
        
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),    # Prevent overfitting
            nn.Linear(num_features, 256),        # First reduction layer
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),                  # Higher dropout in middle
            nn.Linear(256, 64),                  # Second reduction layer  
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),                  # Final dropout
            nn.Linear(64, num_classes)           # Output layer
        )
        
        # Initialize new layers with appropriate weight schemes
        self._initialize_weights()
    
    def _initialize_weights(self):
        # Use proper initialization for new layers (weight initialization strategy)
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.in_channels == self.num_bands:
                # Kaiming initialization for ReLU activations
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear) and m in self.backbone.classifier:
                # Xavier initialization for linear layers
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.backbone(x)

# Load metadata Excel file with image names and labels (data loading pipeline)
try:
    df = pd.read_excel(excel_file)
    print(f"Loaded Excel file with {len(df)} entries")
except FileNotFoundError:
    print(f"Error: Could not find Excel file {excel_file}")
    exit()

# Build lists of valid image paths and corresponding labels (data validation step)
image_paths = []
labels = []
print(f"Looking for images in: {image_dir}")

for _, row in df.iterrows():
    file_name = row['Image_Name']
    file_path = os.path.join(image_dir, f'{file_name}.npy')  # PCA files are .npy format
    
    if os.path.exists(file_path):
        try:
            # Verify each image has correct number of spectral bands
            test_image = np.load(file_path)
            if test_image.shape[2] == num_bands:
                image_paths.append(file_path)
                labels.append(row['SPFMV_Status'])  # Disease status column from Excel
            else:
                print(f"Warning: Image {file_name} has {test_image.shape[2]} bands, expected {num_bands}")
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    else:
        print(f"Image not found: {file_path}")

print(f"Found {len(image_paths)} valid images")
if len(image_paths) == 0:
    print("Error: No images found!")
    exit()

# Verify image dimensions and get actual parameters from data (data inspection)
sample_image = np.load(image_paths[0])
print(f"Image shape: {sample_image.shape}")

# Convert string labels to integers for PyTorch compatibility (label encoding)
unique_labels = list(set(labels))
print(f"Labels: {unique_labels}")

label_to_int = {label: i for i, label in enumerate(unique_labels)}
print(f"Label mapping: {label_to_int}")

labels = [label_to_int[label] for label in labels]
class_counts = Counter(labels)
print(f"Class distribution: {dict(class_counts)}")

# Calculate balanced weights to handle class imbalance during training (class balancing)
from sklearn.utils.class_weight import compute_class_weight
unique_classes = np.unique(labels)
class_weights = compute_class_weight('balanced', classes=unique_classes, y=labels)
class_weights_dict = {i: weight for i, weight in zip(unique_classes, class_weights)}
print(f"Class weights: {class_weights_dict}")

# Update configuration based on actual data properties
num_classes = len(unique_classes)
actual_num_bands = sample_image.shape[2]
print(f"Final config: {num_classes} classes, {actual_num_bands} bands")


# Configure compute device and check GPU availability (hardware setup)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory // 1024**3} GB")

# Set up mixed precision training for faster computation on modern GPUs (optimization setup)
scaler = None
if mixed_precision_training and device.type == 'cuda':
    from torch.cuda.amp import GradScaler
    from torch.amp import autocast
    scaler = GradScaler()
    print("Mixed precision enabled")
else:
    print("Standard precision")

# Save all configuration parameters for reproducibility and reference (experiment tracking)
training_config = {
    'model_save_name': model_save_name,
    'results_save_name': results_save_name,
    'image_size': image_size,
    'num_bands': actual_num_bands,
    'num_classes': num_classes,
    'model_name': model_name,
    'num_epochs': num_epochs,
    'batch_size': batch_size,
    'learning_rate': learning_rate,
    'weight_decay': weight_decay,
    'data_augmentation': data_augmentation,
    'mixed_precision': mixed_precision_training,
    'gradient_clipping': gradient_clipping,
    'shuffle': shuffle,
    'random_seed': random_seed,
    'label_mapping': str(label_to_int),
    'class_distribution': str(dict(class_counts)),
    'class_weights': str(class_weights_dict),
    'pca_reduced': True,
    'original_bands': 200,                    # Original hyperspectral bands before PCA
    'pca_compression_ratio': '40x (200→5 bands)',  # Compression achieved
    'pca_variance_explained': '98.48%'        # Variance retained by PCA
}

# Write configuration to Excel file for later reference
params_df = pd.DataFrame(list(training_config.items()), columns=['Parameter', 'Value'])
with pd.ExcelWriter(results_file_path, engine='openpyxl') as writer:
    params_df.to_excel(writer, sheet_name='Parameters', index=False)
print(f"Parameters saved to: {results_file_path}")


# Initialize the modified EfficientNet model and move to GPU (model setup)
print(f"Initializing {model_name}...")
model = PCAHyperspectralEfficientNet(model_name, actual_num_bands, num_classes).to(device)

# Count model parameters to understand computational complexity
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Parameters: {trainable_params:,} trainable / {total_params:,} total")

# Set up loss function and optimizer (training components)
criterion = nn.CrossEntropyLoss()  # Standard for multi-class classification
optimizer = optim.Adam(
    model.parameters(), 
    lr=learning_rate, 
    weight_decay=weight_decay  # L2 regularization built into Adam
)

print(f"Loss: CrossEntropyLoss")
print(f"Optimizer: Adam (lr={learning_rate}, weight_decay={weight_decay})")


# Create train/validation splits and data loaders (data pipeline setup)
print("Preparing data loaders...")
# Stratified split maintains class proportions in both train and validation sets
train_idx, val_idx = train_test_split(
    np.arange(len(image_paths)), 
    test_size=validation_split, 
    random_state=RANDOM_SEED,
    stratify=labels,  # Ensures balanced splits
    shuffle=shuffle
)

# Create dataset objects for training (with augmentation) and validation (without)
train_dataset = PCAHyperspectralDataset(
    image_files=[image_paths[i] for i in train_idx],
    labels=[labels[i] for i in train_idx],
    image_size=image_size,
    augment=data_augmentation  # Enable augmentation for training
)

val_dataset = PCAHyperspectralDataset(
    image_files=[image_paths[i] for i in val_idx],
    labels=[labels[i] for i in val_idx], 
    image_size=image_size,
    augment=False  # No augmentation for validation (consistent evaluation)
)

# Set up weighted sampling to handle class imbalance (balanced training strategy)
train_labels = [labels[i] for i in train_idx]
train_class_counts = Counter(train_labels)
train_weights = [1.0 / train_class_counts[label] for label in train_labels]
train_sampler = WeightedRandomSampler(train_weights, len(train_weights))

# Create data loaders for batch processing during training
train_loader = DataLoader(
    train_dataset, 
    batch_size=batch_size, 
    sampler=train_sampler  # Use weighted sampling for balanced batches
)
val_loader = DataLoader(
    val_dataset, 
    batch_size=batch_size, 
    shuffle=False  # Fixed order for consistent validation
)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Training class distribution: {dict(train_class_counts)}")


# Initialize tracking variables for training progress (metrics tracking setup)
print("Starting training...")
training_start_time = time.time()

# Lists to store metrics across epochs for plotting and analysis
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []
best_val_accuracy = 0.0
epoch_results = []  # Detailed results for Excel export

# Storage for detailed prediction analysis during validation
all_predictions = []
detailed_predictions = []
val_image_names = [  # Extract image names for detailed tracking
    os.path.basename(image_paths[i]).replace('.npy', '') for i in val_idx
]
training_times = []  # Track training speed per epoch

# Main training loop - iterate through specified number of epochs (training loop)
for epoch in range(num_epochs):
    epoch_start_time = time.time()
    print(f"\nEpoch {epoch+1}/{num_epochs}")
    
    # Set model to training mode - enables dropout and batch norm updates (training phase)
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for batch_idx, (images, targets) in enumerate(train_loader):
        images, targets = images.to(device), targets.to(device)
        
        optimizer.zero_grad()
        
        # Choose between mixed precision and standard training (computational efficiency)
        if mixed_precision_training and scaler:
            # Mixed precision: faster training with minimal accuracy loss
            with autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, targets)
            
            # Backward pass with gradient scaling to prevent underflow
            scaler.scale(loss).backward()
            
            # Apply gradient clipping to prevent exploding gradients
            if gradient_clipping:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
            
            scaler.step(optimizer)
            scaler.update()
        else:
            # Standard precision training - more stable but slower
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            
            # Clip gradients if enabled for training stability
            if gradient_clipping:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
            
            optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        train_correct += predicted.eq(targets).sum().item()
        train_total += targets.size(0)
        
        if batch_idx % 10 == 0:
            batch_acc = 100. * predicted.eq(targets).sum().item() / targets.size(0)
            print(f"  Batch {batch_idx}: Loss={loss.item():.4f}, Acc={batch_acc:.1f}%")
    
    # Calculate training metrics for this epoch
    train_accuracy = 100. * train_correct / train_total
    train_loss /= len(train_loader)
    
    # Switch to evaluation mode - disables dropout and batch norm updates (validation phase)
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    all_val_preds = []
    all_val_targets = []
    
    # Storage for detailed prediction analysis (for Excel export and analysis)
    epoch_predictions = []
    epoch_targets = []
    epoch_probabilities = []  # Full probability distributions
    epoch_confidence = []     # Confidence scores (max probability)
    
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(val_loader):
            images, targets = images.to(device), targets.to(device)
            
            if mixed_precision_training:
                with autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, targets)
            else:
                outputs = model(images)
                loss = criterion(outputs, targets)
            
            val_loss += loss.item()
            
            # Convert logits to probabilities and get predictions (probability analysis)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            # Accumulate validation accuracy statistics
            val_correct += predicted.eq(targets).sum().item()
            val_total += targets.size(0)
            
            # Store predictions for metric calculations
            all_val_preds.extend(predicted.cpu().numpy())
            all_val_targets.extend(targets.cpu().numpy())
            
            # Store detailed information for comprehensive analysis
            epoch_predictions.extend(predicted.cpu().numpy())
            epoch_targets.extend(targets.cpu().numpy())
            epoch_probabilities.extend(probabilities.cpu().numpy())
            epoch_confidence.extend(confidence.cpu().numpy())
    
    # Calculate final validation metrics for this epoch
    val_accuracy = 100. * val_correct / val_total
    val_loss /= len(val_loader)
    
    # Track epoch timing for performance monitoring
    epoch_duration = time.time() - epoch_start_time
    training_times.append(epoch_duration)
    
    # Store basic metrics for plotting and trend analysis
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)
    
    # Calculate detailed classification metrics for comprehensive evaluation (binary classification metrics)
    if len(set(all_val_targets)) == 2:  # Only for binary classification problems
        from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
        try:
            roc_auc = roc_auc_score(all_val_targets, all_val_preds)
            precision, recall, f1, _ = precision_recall_fscore_support(
                all_val_targets, all_val_preds, average='weighted', zero_division=0
            )
            
            # Calculate confusion matrix components for sensitivity/specificity
            tn, fp, fn, tp = metrics.confusion_matrix(all_val_targets, all_val_preds).ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True negative rate
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # True positive rate
        except:
            # Handle edge cases where metrics can't be calculated
            roc_auc = precision = recall = f1 = specificity = sensitivity = 0.0
            tp = fn = tn = fp = 0
    else:
        # Set default values for non-binary classification
        roc_auc = precision = recall = f1 = specificity = sensitivity = 0.0
        tp = fn = tn = fp = 0
    

    # Calculate average prediction confidence for this epoch (confidence analysis)
    avg_confidence = np.mean(epoch_confidence) if len(epoch_confidence) > 0 else 0
    
    # Store detailed predictions with all metadata for comprehensive analysis (detailed tracking)
    epoch_predictions_detailed = {
        'epoch': epoch + 1,
        'predicted': epoch_predictions.copy(),
        'actual': epoch_targets.copy(),
        'probabilities': epoch_probabilities.copy(),
        'confidence': epoch_confidence.copy(),
        'image_names': val_image_names.copy()  # Track which images for error analysis
    }
    all_predictions.append(epoch_predictions_detailed)
    
    # Print epoch results
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%")
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%")
    if roc_auc > 0:
        print(f"ROC AUC: {roc_auc:.4f}, F1: {f1:.4f}")
    
    # Save model checkpoint with complete training state (model checkpointing)
    epoch_model_save_name = f"PCA_EfficientNet_{model_name}_Model_Epoch_{epoch+1:03d}.pth"
    epoch_model_save_path = os.path.join(model_save_folder, epoch_model_save_name)
    torch.save({
        'model_state_dict': model.state_dict(),
        'epoch': epoch + 1,
        'train_loss': train_loss,
        'train_accuracy': train_accuracy,
        'val_loss': val_loss,
        'val_accuracy': val_accuracy,
        'model_name': model_name,
        'num_bands': actual_num_bands,
        'num_classes': num_classes,
        'image_size': image_size
    }, epoch_model_save_path)
    
    # Track best performing model based on validation accuracy (best model tracking)
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        print(f"New best validation accuracy! Val Acc: {val_accuracy:.2f}% (Epoch {epoch+1})")
    
    print(f"Model saved: {epoch_model_save_name}")
    

    unique_predictions = len(set(epoch_predictions))
    epoch_results.append({
        'epoch': epoch + 1,
        'train_loss': train_loss,
        'train_accuracy': train_accuracy,
        'val_loss': val_loss,
        'val_accuracy': val_accuracy,
        'roc_auc': roc_auc if num_classes == 2 else 'N/A',
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'specificity': specificity,
        'sensitivity': sensitivity,
        'true_positives': tp,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        'epoch_duration_seconds': epoch_duration,
        'average_confidence': avg_confidence,
        'current_lr': optimizer.param_groups[0]['lr'],
        'accuracy_gap': train_accuracy - val_accuracy,  # Overfitting indicator
        'unique_predictions': unique_predictions,
        'predictions_summary': str(dict(Counter(epoch_predictions)))
    })
    
    # Generate Excel reports with charts and detailed results (comprehensive reporting)
    params_df = pd.DataFrame(list(training_config.items()), columns=['Parameter', 'Value'])
    epoch_results_df = pd.DataFrame(epoch_results)
    
    # Prepare detailed predictions data for Excel export (prediction analysis)
    predictions_data = []
    for pred_data in all_predictions:
        for i in range(len(pred_data['predicted'])):
            row_data = {
                'epoch': pred_data['epoch'],
                'image_name': pred_data['image_names'][i],
                'predicted_label': pred_data['predicted'][i],
                'actual_label': pred_data['actual'][i],
                'correct': pred_data['predicted'][i] == pred_data['actual'][i],
                'confidence': pred_data['confidence'][i]
            }
            
            # Add class probabilities
            for class_idx in range(num_classes):
                row_data[f'prob_class_{class_idx}'] = pred_data['probabilities'][i][class_idx]
            
            prob_str = ", ".join([f"Class_{j}: {pred_data['probabilities'][i][j]:.4f}" 
                                for j in range(num_classes)])
            row_data['probabilities_all'] = prob_str
            
            predictions_data.append(row_data)
    
    predictions_df = pd.DataFrame(predictions_data)
    

    prediction_sheet_number = ((epoch) // 50) + 1
    prediction_sheet_name = f'Predictions_Epochs_{(prediction_sheet_number-1)*50 + 1}-{min(prediction_sheet_number*50, num_epochs)}'
    
    # Save to Excel with multiple sheets
    with pd.ExcelWriter(results_file_path, engine='openpyxl') as writer:
        params_df.to_excel(writer, sheet_name='Parameters', index=False)
        epoch_results_df.to_excel(writer, sheet_name='Results', index=False)
        predictions_df.to_excel(writer, sheet_name=prediction_sheet_name, index=False)
    
    # Add interactive charts to Excel for visual analysis (data visualization)
    try:
        import openpyxl
        wb = openpyxl.load_workbook(results_file_path)
        ws = wb['Results']
        
        # Clear any existing charts before adding new ones
        ws._charts = []
        
        max_row = len(epoch_results) + 1
        categories = Reference(ws, min_col=1, min_row=2, max_row=max_row)
        
        # Chart 1: Training and Validation Accuracy
        chart1 = LineChart()
        chart1.title = "Training & Validation Accuracy"
        chart1.x_axis.title = "Epoch"
        chart1.y_axis.title = "Accuracy (%)"
        
        # Train accuracy (column 3)
        train_acc_data = Reference(ws, min_col=3, min_row=1, max_col=3, max_row=max_row)
        chart1.add_data(train_acc_data, titles_from_data=True)
        chart1.set_categories(categories)
        
        # Val accuracy (column 5)
        val_acc_data = Reference(ws, min_col=5, min_row=1, max_col=5, max_row=max_row)
        chart1.add_data(val_acc_data, titles_from_data=True)
        chart1.set_categories(categories)
        
        ws.add_chart(chart1, "AA2")
        
        # Chart 2: Training and Validation Loss
        chart2 = LineChart()
        chart2.title = "Training & Validation Loss"
        chart2.x_axis.title = "Epoch"
        chart2.y_axis.title = "Loss"
        
        # Train loss (column 2)
        train_loss_data = Reference(ws, min_col=2, min_row=1, max_col=2, max_row=max_row)
        chart2.add_data(train_loss_data, titles_from_data=True)
        chart2.set_categories(categories)
        
        # Val loss (column 4)
        val_loss_data = Reference(ws, min_col=4, min_row=1, max_col=4, max_row=max_row)
        chart2.add_data(val_loss_data, titles_from_data=True)
        chart2.set_categories(categories)
        
        ws.add_chart(chart2, "AA18")
        
        # Chart 3: ROC AUC (if binary classification)
        if num_classes == 2:
            chart3 = LineChart()
            chart3.title = "ROC AUC Score"
            chart3.x_axis.title = "Epoch"
            chart3.y_axis.title = "ROC AUC"
            
            # ROC AUC (column 6)
            roc_data = Reference(ws, min_col=6, min_row=1, max_col=6, max_row=max_row)
            chart3.add_data(roc_data, titles_from_data=True)
            chart3.set_categories(categories)
            
            ws.add_chart(chart3, "AA34")
        
        # Chart 4: Precision, Recall, F1-Score
        chart4 = LineChart()
        chart4.title = "Precision, Recall & F1-Score"
        chart4.x_axis.title = "Epoch"
        chart4.y_axis.title = "Score"
        
        # Precision (column 7), Recall (column 8), F1-Score (column 9)
        precision_data = Reference(ws, min_col=7, min_row=1, max_col=7, max_row=max_row)
        chart4.add_data(precision_data, titles_from_data=True)
        chart4.set_categories(categories)
        
        recall_data = Reference(ws, min_col=8, min_row=1, max_col=8, max_row=max_row)
        chart4.add_data(recall_data, titles_from_data=True)
        
        f1_data = Reference(ws, min_col=9, min_row=1, max_col=9, max_row=max_row)
        chart4.add_data(f1_data, titles_from_data=True)
        
        ws.add_chart(chart4, "AA50")
        
        # Chart 5: Average Confidence
        chart5 = LineChart()
        chart5.title = "Average Prediction Confidence"
        chart5.x_axis.title = "Epoch"
        chart5.y_axis.title = "Confidence"
        
        # Average confidence (column 16)
        confidence_data = Reference(ws, min_col=16, min_row=1, max_col=16, max_row=max_row)
        chart5.add_data(confidence_data, titles_from_data=True)
        chart5.set_categories(categories)
        
        ws.add_chart(chart5, "AQ2")
        
        # Chart 6: Overfitting Monitor (Train-Val Gap)
        chart6 = LineChart()
        chart6.title = "Overfitting Monitor (Train-Val Accuracy Gap)"
        chart6.x_axis.title = "Epoch"
        chart6.y_axis.title = "Accuracy Gap (%)"
        
        # Accuracy gap (column 18)
        gap_data = Reference(ws, min_col=18, min_row=1, max_col=18, max_row=max_row)
        chart6.add_data(gap_data, titles_from_data=True)
        chart6.set_categories(categories)
        
        ws.add_chart(chart6, "AQ18")
        
        # Chart 7: Training Efficiency (Epoch Duration)
        chart7 = LineChart()
        chart7.title = "Training Efficiency (Epoch Duration)"
        chart7.x_axis.title = "Epoch"
        chart7.y_axis.title = "Duration (seconds)"
        
        # Epoch duration (column 15)
        duration_data = Reference(ws, min_col=15, min_row=1, max_col=15, max_row=max_row)
        chart7.add_data(duration_data, titles_from_data=True)
        chart7.set_categories(categories)
        
        ws.add_chart(chart7, "AQ34")
        
        wb.save(results_file_path)
        
    except Exception as e:
        print(f"Could not create charts in Excel: {e}")
    

    with pd.ExcelWriter(results_file_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        params_df.to_excel(writer, sheet_name='Parameters', index=False)
        epoch_results_df.to_excel(writer, sheet_name='Training_Results', index=False)
        predictions_df.to_excel(writer, sheet_name=prediction_sheet_name, index=False)

# 13. Final results and cleanup
training_time = time.time() - training_start_time
print(f"\nTraining completed in {training_time:.2f} seconds")
print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
print(f"Total epochs trained: {len(train_losses)}")
print(f"Average epoch duration: {np.mean(training_times):.2f} seconds")

# Generate comprehensive final Excel report with additional sheets
try:
    # Calculate final metrics from last epoch
    if len(all_predictions) > 0:
        final_pred_data = all_predictions[-1]
        final_predictions = final_pred_data['predicted']
        final_targets = final_pred_data['actual']
        final_image_names = final_pred_data['image_names']
        final_probabilities = final_pred_data['probabilities']
        final_confidence = final_pred_data['confidence']
        
        # Classification report
        classification_rep = metrics.classification_report(
            final_targets, final_predictions, 
            target_names=[f'Class_{i}' for i in range(num_classes)],
            output_dict=True
        )
        
        # Confusion Matrix
        conf_matrix = metrics.confusion_matrix(final_targets, final_predictions)
        
        print("\nFinal Classification Report:")
        print(metrics.classification_report(
            final_targets, final_predictions, 
            target_names=[f'Class_{i}' for i in range(num_classes)]
        ))
        
        print(f"\nConfusion Matrix:")
        print(conf_matrix)
        
        # Create comprehensive Excel file with all sheets
        with pd.ExcelWriter(results_file_path, engine='openpyxl') as writer:
            # Parameters sheet
            params_df = pd.DataFrame(list(training_config.items()), columns=['Parameter', 'Value'])
            params_df.to_excel(writer, sheet_name='Parameters', index=False)
            
            # Results sheet with all epoch data
            epoch_results_df = pd.DataFrame(epoch_results)
            epoch_results_df.to_excel(writer, sheet_name='Results', index=False)
            
            # All predictions sheet
            predictions_data = []
            for pred_data in all_predictions:
                for i in range(len(pred_data['predicted'])):
                    row_data = {
                        'epoch': pred_data['epoch'],
                        'image_name': pred_data['image_names'][i],
                        'predicted_label': pred_data['predicted'][i],
                        'actual_label': pred_data['actual'][i],
                        'correct': pred_data['predicted'][i] == pred_data['actual'][i],
                        'confidence': pred_data['confidence'][i]
                    }
                    
                    # Add class probabilities
                    for class_idx in range(num_classes):
                        row_data[f'prob_class_{class_idx}'] = pred_data['probabilities'][i][class_idx]
                    
                    # Add probability string for readability
                    prob_str = ", ".join([f"Class_{j}: {pred_data['probabilities'][i][j]:.4f}" 
                                        for j in range(num_classes)])
                    row_data['probabilities_all'] = prob_str
                    
                    predictions_data.append(row_data)
            
            predictions_df = pd.DataFrame(predictions_data)
            predictions_df.to_excel(writer, sheet_name='All_Predictions', index=False)
            
            # Final epoch predictions sheet
            final_predictions_data = []
            for i in range(len(final_predictions)):
                row_data = {
                    'image_name': final_image_names[i],
                    'predicted_label': final_predictions[i],
                    'actual_label': final_targets[i],
                    'correct': final_predictions[i] == final_targets[i],
                    'confidence': final_confidence[i]
                }
                
                # Add individual class probabilities
                for class_idx in range(num_classes):
                    row_data[f'prob_class_{class_idx}'] = final_probabilities[i][class_idx]
                
                final_predictions_data.append(row_data)
            
            final_predictions_df = pd.DataFrame(final_predictions_data)
            final_predictions_df.to_excel(writer, sheet_name='Final_Predictions', index=False)
            
            # Classification metrics per class
            class_metrics = []
            for class_name in [f'Class_{i}' for i in range(num_classes)]:
                if class_name in classification_rep:
                    class_metrics.append({
                        'Class': class_name,
                        'Precision': classification_rep[class_name]['precision'],
                        'Recall': classification_rep[class_name]['recall'],
                        'F1_Score': classification_rep[class_name]['f1-score'],
                        'Support': classification_rep[class_name]['support']
                    })
            
            class_metrics_df = pd.DataFrame(class_metrics)
            class_metrics_df.to_excel(writer, sheet_name='Class_Metrics', index=False)
            
            # Confusion matrix
            cm_df = pd.DataFrame(
                conf_matrix,
                columns=[f'Predicted_{i}' for i in range(num_classes)],
                index=[f'True_{i}' for i in range(num_classes)]
            )
            cm_df.to_excel(writer, sheet_name='Confusion_Matrix')
            
            # Training summary
            summary_data = {
                'Metric': [
                    'Total_Training_Time_Seconds', 'Best_Validation_Accuracy', 
                    'Final_Training_Accuracy', 'Final_Validation_Accuracy',
                    'Total_Epochs', 'Average_Epoch_Duration', 'Model_Architecture',
                    'PCA_Bands', 'Image_Size', 'Batch_Size', 'Learning_Rate',
                    'Weight_Decay', 'Total_Parameters', 'Trainable_Parameters'
                ],
                'Value': [
                    training_time, best_val_accuracy,
                    train_accuracies[-1], val_accuracies[-1],
                    len(train_losses), np.mean(training_times), model_name,
                    actual_num_bands, str(image_size), batch_size, learning_rate,
                    weight_decay, total_params, trainable_params
                ]
            }
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        print(f"Comprehensive results saved to: {results_file_path}")
        print("Excel contains: Parameters, Results, All_Predictions, Final_Predictions, Class_Metrics, Confusion_Matrix, Summary")
        
except Exception as e:
    print(f"Error creating comprehensive Excel report: {e}")
    # Fallback to basic reporting
    results_df = pd.DataFrame(epoch_results)
    with pd.ExcelWriter(results_file_path, engine='openpyxl') as writer:
        params_df.to_excel(writer, sheet_name='Parameters', index=False)
        results_df.to_excel(writer, sheet_name='Training_Results', index=False)

# Create final visualizations
try:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs_range = range(1, len(train_losses) + 1)
    
    # Training and validation loss
    axes[0, 0].plot(epochs_range, train_losses, 'b-', label='Training Loss')
    axes[0, 0].plot(epochs_range, val_losses, 'r-', label='Validation Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epochs')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Training and validation accuracy
    axes[0, 1].plot(epochs_range, train_accuracies, 'b-', label='Training Accuracy')
    axes[0, 1].plot(epochs_range, val_accuracies, 'r-', label='Validation Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].set_xlabel('Epochs')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # ROC AUC over time
    roc_scores = [r['roc_auc'] for r in epoch_results]
    axes[1, 0].plot(epochs_range, roc_scores, 'g-', label='ROC AUC')
    axes[1, 0].set_title('ROC AUC Score Over Time')
    axes[1, 0].set_xlabel('Epochs')
    axes[1, 0].set_ylabel('ROC AUC')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # F1 Score over time
    f1_scores = [r['f1_score'] for r in epoch_results]
    axes[1, 1].plot(epochs_range, f1_scores, 'orange', label='F1 Score')
    axes[1, 1].set_title('F1 Score Over Time')
    axes[1, 1].set_xlabel('Epochs')
    axes[1, 1].set_ylabel('F1 Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_save_folder, f'PCA_EfficientNet_Training_Plots_{now}.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()
    
except Exception as e:
    print(f"Could not create plots: {e}")

print(f"\nFinal model saved to: {model_save_path}")
print(f"Training results saved to: {results_file_path}")
print("\nTraining completed successfully!")
print(f"Results saved to: {results_file_path}")
print(f"Model saved to: {model_save_path}")
