# Model Evaluation and ROC Analysis Script
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import datetime
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve, roc_auc_score, auc, precision_recall_curve,
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import openpyxl
from openpyxl.chart import LineChart, Reference, ScatterChart
import warnings
warnings.filterwarnings('ignore')

# Configuration parameters - update these paths for your specific setup
MODEL_PATH = r"F:\C_Blake_Images\Best FInal Model 9-29-25"  # Folder containing saved models
TEST_DATA_EXCEL = r"F:\C_Blake_Images\Offical Model Train Dataset Sweets Balanced refined.xlsx"
TEST_IMAGE_DIR = r"F:\C_Blake_Images\PCA Transformed Images"
RESULTS_SAVE_FOLDER = r"F:\C_Blake_Images\Best FInal Model 9-29-25"

# Model parameters (must match training configuration)
IMAGE_SIZE = (512, 512)
NUM_BANDS = 5
NUM_CLASSES = 2
MODEL_NAME = "efficientnet_b1"
VALIDATION_SPLIT = 0.3
RANDOM_SEED = 42

# Set random seeds for reproducibility
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)

class PCAAugmentation:
    def __init__(self, enable=False):
        self.enable = enable
        
    def __call__(self, image):
        return image

class PCAHyperspectralDataset(Dataset):
    def __init__(self, image_files, labels, image_size, augment=False):
        self.image_files = image_files
        self.labels = labels
        self.image_size = image_size
        self.augmentation = PCAAugmentation(enable=augment)
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        image = np.load(self.image_files[idx])
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)
        image = self.augmentation(image)
        
        if image.shape[1:] != self.image_size:
            image = torch.nn.functional.interpolate(
                image.unsqueeze(0),
                size=self.image_size, 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0)
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label

class PCAHyperspectralEfficientNet(nn.Module):
    def __init__(self, model_name, num_bands, num_classes):
        super(PCAHyperspectralEfficientNet, self).__init__()
        self.model_name = model_name
        self.num_bands = num_bands
        
        if model_name == "efficientnet_b0":
            self.backbone = models.efficientnet_b0(weights=None)
        elif model_name == "efficientnet_b1":
            self.backbone = models.efficientnet_b1(weights=None)
        elif model_name == "efficientnet_b2":
            self.backbone = models.efficientnet_b2(weights=None)
        else:
            raise ValueError(f"Unsupported model variant: {model_name}")
        
        original_first_layer = self.backbone.features[0][0]
        
        self.backbone.features[0][0] = nn.Conv2d(
            in_channels=num_bands,
            out_channels=original_first_layer.out_channels,
            kernel_size=original_first_layer.kernel_size,
            stride=original_first_layer.stride,
            padding=original_first_layer.padding,
            bias=False
        )
        
        num_features = self.backbone.classifier[1].in_features
        
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(64, num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.in_channels == self.num_bands:
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear) and m in self.backbone.classifier:
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.backbone(x)

def load_model_checkpoint(model_path, device):
    """Load a saved model checkpoint and return the model and metadata"""
    checkpoint = torch.load(model_path, map_location=device)
    
    model = PCAHyperspectralEfficientNet(
        MODEL_NAME, 
        NUM_BANDS, 
        NUM_CLASSES
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    metadata = {
        'epoch': checkpoint.get('epoch', 'Unknown'),
        'train_accuracy': checkpoint.get('train_accuracy', 'Unknown'),
        'val_accuracy': checkpoint.get('val_accuracy', 'Unknown'),
        'train_loss': checkpoint.get('train_loss', 'Unknown'),
        'val_loss': checkpoint.get('val_loss', 'Unknown')
    }
    
    return model, metadata

def evaluate_model(model, data_loader, device):
    """Evaluate model and return predictions, probabilities, and targets"""
    model.eval()
    all_predictions = []
    all_probabilities = []
    all_targets = []
    all_confidence = []
    
    with torch.no_grad():
        for images, targets in data_loader:
            images, targets = images.to(device), targets.to(device)
            
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_confidence.extend(confidence.cpu().numpy())
    
    return all_predictions, all_probabilities, all_targets, all_confidence

def calculate_metrics(y_true, y_pred, y_prob, num_classes):
    """Calculate comprehensive classification metrics"""
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm
    
    # Binary classification specific metrics
    if num_classes == 2:
        tn, fp, fn, tp = cm.ravel()
        metrics['true_positives'] = tp
        metrics['true_negatives'] = tn
        metrics['false_positives'] = fp
        metrics['false_negatives'] = fn
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['precision_class1'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['recall_class1'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
        metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value
    
    # ROC AUC calculation
    if num_classes == 2:
        metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
    else:
        # Multi-class ROC AUC
        y_true_binarized = label_binarize(y_true, classes=range(num_classes))
        if y_true_binarized.shape[1] > 1:
            metrics['roc_auc_ovr'] = roc_auc_score(y_true_binarized, y_prob, multi_class='ovr')
            metrics['roc_auc_ovo'] = roc_auc_score(y_true_binarized, y_prob, multi_class='ovo')
    
    # Per-class metrics
    class_report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    metrics['per_class_metrics'] = class_report
    
    return metrics

def plot_roc_curves(y_true, y_prob, num_classes, save_path):
    """Generate ROC curves for binary or multi-class classification"""
    # Create square figure for ROC curve only
    plt.figure(figsize=(8, 8))
    
    if num_classes == 2:
        # Binary classification ROC
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color='darkorange', lw=3, 
                label=f'ROC Curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.0])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(True, alpha=0.3)
        
        # Make the plot square by setting equal aspect ratio
        plt.gca().set_aspect('equal', adjustable='box')
        
    else:
        # Multi-class ROC
        y_true_binarized = label_binarize(y_true, classes=range(num_classes))
        
        colors = plt.cm.Set1(np.linspace(0, 1, num_classes))
        
        for i in range(num_classes):
            fpr, tpr, _ = roc_curve(y_true_binarized[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, color=colors[i], lw=3,
                    label=f'Class {i} (AUC = {roc_auc:.4f})')
        
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.0])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Multi-class ROC Curves', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(True, alpha=0.3)
        
        # Make the plot square by setting equal aspect ratio
        plt.gca().set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return plt.gcf()

def plot_confusion_matrix(cm, class_names, save_path):
    """Create an annotated confusion matrix heatmap"""
    plt.figure(figsize=(8, 6))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create heatmap
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage'})
    
    plt.title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return plt.gcf()

def create_metrics_table(metrics, model_metadata):
    """Create comprehensive metrics table"""
    metrics_data = []
    
    # Model information
    metrics_data.extend([
        {'Category': 'Model Info', 'Metric': 'Training Epoch', 'Value': model_metadata['epoch']},
        {'Category': 'Model Info', 'Metric': 'Training Accuracy', 'Value': f"{model_metadata['train_accuracy']:.4f}%" if isinstance(model_metadata['train_accuracy'], (int, float)) else model_metadata['train_accuracy']},
        {'Category': 'Model Info', 'Metric': 'Validation Accuracy', 'Value': f"{model_metadata['val_accuracy']:.4f}%" if isinstance(model_metadata['val_accuracy'], (int, float)) else model_metadata['val_accuracy']},
        {'Category': 'Model Info', 'Metric': 'Training Loss', 'Value': f"{model_metadata['train_loss']:.6f}" if isinstance(model_metadata['train_loss'], (int, float)) else model_metadata['train_loss']},
        {'Category': 'Model Info', 'Metric': 'Validation Loss', 'Value': f"{model_metadata['val_loss']:.6f}" if isinstance(model_metadata['val_loss'], (int, float)) else model_metadata['val_loss']},
    ])
    
    # Overall performance
    metrics_data.extend([
        {'Category': 'Overall Performance', 'Metric': 'Test Accuracy', 'Value': f"{metrics['accuracy']:.4f}"},
        {'Category': 'Overall Performance', 'Metric': 'Macro Precision', 'Value': f"{metrics['precision_macro']:.4f}"},
        {'Category': 'Overall Performance', 'Metric': 'Macro Recall', 'Value': f"{metrics['recall_macro']:.4f}"},
        {'Category': 'Overall Performance', 'Metric': 'Macro F1-Score', 'Value': f"{metrics['f1_macro']:.4f}"},
        {'Category': 'Overall Performance', 'Metric': 'Weighted Precision', 'Value': f"{metrics['precision_weighted']:.4f}"},
        {'Category': 'Overall Performance', 'Metric': 'Weighted Recall', 'Value': f"{metrics['recall_weighted']:.4f}"},
        {'Category': 'Overall Performance', 'Metric': 'Weighted F1-Score', 'Value': f"{metrics['f1_weighted']:.4f}"},
    ])
    
    # ROC AUC scores
    if 'roc_auc' in metrics:
        metrics_data.append({'Category': 'ROC Analysis', 'Metric': 'ROC AUC (Binary)', 'Value': f"{metrics['roc_auc']:.4f}"})
    if 'roc_auc_ovr' in metrics:
        metrics_data.append({'Category': 'ROC Analysis', 'Metric': 'ROC AUC (One-vs-Rest)', 'Value': f"{metrics['roc_auc_ovr']:.4f}"})
    if 'roc_auc_ovo' in metrics:
        metrics_data.append({'Category': 'ROC Analysis', 'Metric': 'ROC AUC (One-vs-One)', 'Value': f"{metrics['roc_auc_ovo']:.4f}"})
    
    # Binary classification metrics
    if 'sensitivity' in metrics:
        metrics_data.extend([
            {'Category': 'Binary Classification', 'Metric': 'Sensitivity (Recall)', 'Value': f"{metrics['sensitivity']:.4f}"},
            {'Category': 'Binary Classification', 'Metric': 'Specificity', 'Value': f"{metrics['specificity']:.4f}"},
            {'Category': 'Binary Classification', 'Metric': 'Positive Predictive Value', 'Value': f"{metrics['ppv']:.4f}"},
            {'Category': 'Binary Classification', 'Metric': 'Negative Predictive Value', 'Value': f"{metrics['npv']:.4f}"},
            {'Category': 'Binary Classification', 'Metric': 'True Positives', 'Value': str(metrics['true_positives'])},
            {'Category': 'Binary Classification', 'Metric': 'True Negatives', 'Value': str(metrics['true_negatives'])},
            {'Category': 'Binary Classification', 'Metric': 'False Positives', 'Value': str(metrics['false_positives'])},
            {'Category': 'Binary Classification', 'Metric': 'False Negatives', 'Value': str(metrics['false_negatives'])},
        ])
    
    # Per-class metrics
    if 'per_class_metrics' in metrics:
        for class_idx, class_data in metrics['per_class_metrics'].items():
            if isinstance(class_data, dict) and class_idx not in ['accuracy', 'macro avg', 'weighted avg']:
                metrics_data.extend([
                    {'Category': f'Class {class_idx}', 'Metric': 'Precision', 'Value': f"{class_data['precision']:.4f}"},
                    {'Category': f'Class {class_idx}', 'Metric': 'Recall', 'Value': f"{class_data['recall']:.4f}"},
                    {'Category': f'Class {class_idx}', 'Metric': 'F1-Score', 'Value': f"{class_data['f1-score']:.4f}"},
                    {'Category': f'Class {class_idx}', 'Metric': 'Support', 'Value': str(class_data['support'])},
                ])
    
    return pd.DataFrame(metrics_data)

def main():
    print("Model Evaluation and ROC Analysis")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Find the latest model file
    model_files = [f for f in os.listdir(MODEL_PATH) if f.endswith('.pth') and 'Model' in f]
    if not model_files:
        print(f"No model files found in {MODEL_PATH}")
        return
    
    # Sort by modification time and get the latest
    model_files.sort(key=lambda x: os.path.getmtime(os.path.join(MODEL_PATH, x)), reverse=True)
    latest_model = model_files[0]
    model_path = os.path.join(MODEL_PATH, latest_model)
    
    print(f"Loading model: {latest_model}")
    
    # Load the model
    model, model_metadata = load_model_checkpoint(model_path, device)
    print(f"Model loaded from epoch {model_metadata['epoch']}")
    
    # Load and prepare test data
    print("Loading test data...")
    try:
        df = pd.read_excel(TEST_DATA_EXCEL)
        print(f"Loaded Excel file with {len(df)} entries")
    except FileNotFoundError:
        print(f"Error: Could not find Excel file {TEST_DATA_EXCEL}")
        return
    
    # Build image paths and labels
    image_paths = []
    labels = []
    
    for _, row in df.iterrows():
        file_name = row['Image_Name']
        file_path = os.path.join(TEST_IMAGE_DIR, f'{file_name}.npy')
        
        if os.path.exists(file_path):
            try:
                test_image = np.load(file_path)
                if test_image.shape[2] == NUM_BANDS:
                    image_paths.append(file_path)
                    labels.append(row['SPFMV_Status'])
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
    
    print(f"Found {len(image_paths)} valid images")
    
    # Convert labels to integers
    unique_labels = list(set(labels))
    label_to_int = {label: i for i, label in enumerate(unique_labels)}
    labels = [label_to_int[label] for label in labels]
    
    print(f"Label mapping: {label_to_int}")
    print(f"Class distribution: {dict(Counter(labels))}")
    
    # Create test dataset (using validation split for consistency)
    _, test_idx = train_test_split(
        np.arange(len(image_paths)), 
        test_size=VALIDATION_SPLIT, 
        random_state=RANDOM_SEED,
        stratify=labels,
        shuffle=True
    )
    
    test_dataset = PCAHyperspectralDataset(
        image_files=[image_paths[i] for i in test_idx],
        labels=[labels[i] for i in test_idx],
        image_size=IMAGE_SIZE,
        augment=False
    )
    
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Evaluate the model
    print("Evaluating model...")
    predictions, probabilities, targets, confidence = evaluate_model(model, test_loader, device)
    
    # Convert to numpy arrays
    predictions = np.array(predictions)
    probabilities = np.array(probabilities)
    targets = np.array(targets)
    confidence = np.array(confidence)
    
    print(f"Average prediction confidence: {np.mean(confidence):.4f}")
    
    # Calculate metrics
    print("Calculating metrics...")
    metrics = calculate_metrics(targets, predictions, probabilities, NUM_CLASSES)
    
    # Generate timestamp for files
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create ROC curves
    print("Generating ROC curves...")
    roc_save_path = os.path.join(RESULTS_SAVE_FOLDER, f"ROC_Curves_{timestamp}.png")
    plot_roc_curves(targets, probabilities, NUM_CLASSES, roc_save_path)
    
    # Create confusion matrix
    print("Generating confusion matrix...")
    cm_save_path = os.path.join(RESULTS_SAVE_FOLDER, f"Confusion_Matrix_{timestamp}.png")
    class_names = [f"Class_{i}" for i in range(NUM_CLASSES)]
    plot_confusion_matrix(metrics['confusion_matrix'], class_names, cm_save_path)
    
    # Create metrics table
    print("Creating metrics table...")
    metrics_df = create_metrics_table(metrics, model_metadata)
    
    # Create detailed predictions table
    image_names = [os.path.basename(image_paths[i]).replace('.npy', '') for i in test_idx]
    predictions_df = pd.DataFrame({
        'Image_Name': image_names,
        'True_Label': targets,
        'Predicted_Label': predictions,
        'Correct': targets == predictions,
        'Confidence': confidence,
        'Class_0_Probability': probabilities[:, 0],
        'Class_1_Probability': probabilities[:, 1] if NUM_CLASSES > 1 else 0
    })
    
    # Save results to Excel
    excel_path = os.path.join(RESULTS_SAVE_FOLDER, f"Model_Evaluation_Results_{timestamp}.xlsx")
    
    print("Saving results to Excel...")
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        # Metrics summary
        metrics_df.to_excel(writer, sheet_name='Metrics_Summary', index=False)
        
        # Detailed predictions
        predictions_df.to_excel(writer, sheet_name='Detailed_Predictions', index=False)
        
        # Confusion matrix
        cm_df = pd.DataFrame(
            metrics['confusion_matrix'],
            columns=[f'Predicted_{i}' for i in range(NUM_CLASSES)],
            index=[f'True_{i}' for i in range(NUM_CLASSES)]
        )
        cm_df.to_excel(writer, sheet_name='Confusion_Matrix')
        
        # Model information
        model_info = pd.DataFrame([
            ['Model File', latest_model],
            ['Evaluation Date', timestamp],
            ['Test Samples', len(test_dataset)],
            ['Device Used', str(device)],
            ['Image Size', str(IMAGE_SIZE)],
            ['Number of Bands', NUM_BANDS],
            ['Number of Classes', NUM_CLASSES]
        ], columns=['Parameter', 'Value'])
        model_info.to_excel(writer, sheet_name='Model_Info', index=False)
    
    # Print summary
    print("\nEvaluation Summary:")
    print("="*50)
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1-Score: {metrics['f1_macro']:.4f}")
    if 'roc_auc' in metrics:
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"\nResults saved to: {excel_path}")
    print(f"ROC curves saved to: {roc_save_path}")
    print(f"Confusion matrix saved to: {cm_save_path}")

if __name__ == "__main__":
    main()