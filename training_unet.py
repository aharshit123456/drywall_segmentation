############# Training #############

# Import data loading functions
from data_load import load_data, PROMPT_TAPING, PROMPT_CRACK
from tqdm import tqdm
import platform
import torch

# Load datasets and create dataloaders
BATCH_SIZE = 8  # Adjust based on your GPU memory

print("Loading datasets and creating dataloaders...")
train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = load_data(
    batch_size=BATCH_SIZE,
    verbose=True
)

print(f"\nDataLoaders created:")
print(f"  Train batches: {len(train_loader)}")
print(f"  Val batches: {len(val_loader)}")
print(f"  Test batches: {len(test_loader)}")

# Test DataLoader
print("\nTesting DataLoader...")
try:
    for batch in tqdm(train_loader, total=min(5, len(train_loader)), desc="Loading batches"):
        print(f"  Batch image shape: {batch['image'].shape}")
        print(f"  Batch mask shape: {batch['mask'].shape}")
        print(f"  Batch prompts: {batch['prompt']}")
        break  # Just test first batch
    print("✓ DataLoader test successful!")
except Exception as e:
    print(f"✗ Error testing DataLoader: {e}")
    import traceback
    traceback.print_exc()


# UNet Architecture for Segmentation
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""
    
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        
        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    UNet architecture for semantic segmentation.
    
    Args:
        n_channels: Number of input channels (3 for RGB)
        n_classes: Number of output classes (1 for binary segmentation)
        bilinear: Use bilinear upsampling instead of transpose convolution
    """
    
    def __init__(self, n_channels=3, n_classes=1, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return torch.sigmoid(logits)  # Apply sigmoid for binary segmentation

    def use_checkpointing(self):
        self.inc = torch.utils.checkpoint(self.inc)
        self.down1 = torch.utils.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint(self.down4)
        self.up1 = torch.utils.checkpoint(self.up1)
        self.up2 = torch.utils.checkpoint(self.up2)
        self.up3 = torch.utils.checkpoint(self.up3)
        self.up4 = torch.utils.checkpoint(self.up4)
        self.outc = torch.utils.checkpoint(self.outc)

print("✓ UNet architecture defined")
print(f"  Input channels: 3 (RGB)")
print(f"  Output channels: 1 (binary mask)")
print(f"  Architecture: Encoder-Decoder with skip connections")

# Initialize two separate UNet models - one for each prompt task
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model 1: UNet for "segment taping area" prompt
unet_taping = UNet(n_channels=3, n_classes=1, bilinear=True).to(device)

# Model 2: UNet for "segment crack" prompt  
unet_crack = UNet(n_channels=3, n_classes=1, bilinear=True).to(device)

# Count parameters
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

taping_params = count_parameters(unet_taping)
crack_params = count_parameters(unet_crack)

print(f"\nModel 1 - UNet for '{PROMPT_TAPING}':")
print(f"  Parameters: {taping_params:,}")
print(f"  Device: {device}")

print(f"\nModel 2 - UNet for '{PROMPT_CRACK}':")
print(f"  Parameters: {crack_params:,}")
print(f"  Device: {device}")

# Test forward pass
print("\nTesting forward pass...")
dummy_input = torch.randn(1, 3, 512, 512).to(device)
with torch.no_grad():
    taping_output = unet_taping(dummy_input)
    crack_output = unet_crack(dummy_input)
    
print(f"  Input shape: {dummy_input.shape}")
print(f"  Taping model output shape: {taping_output.shape}")
print(f"  Crack model output shape: {crack_output.shape}")
print("✓ Models initialized successfully!")

# Loss function and optimizer setup
import torch.optim as optim
from torch.nn import BCEWithLogitsLoss

# Loss function: Binary Cross Entropy (suitable for binary segmentation)
# Note: We use BCEWithLogitsLoss which combines sigmoid + BCE for numerical stability
# But our UNet already applies sigmoid, so we'll use regular BCE
criterion = nn.BCELoss()

# Optimizers for each model
learning_rate = 1e-4
optimizer_taping = optim.Adam(unet_taping.parameters(), lr=learning_rate, weight_decay=1e-5)
optimizer_crack = optim.Adam(unet_crack.parameters(), lr=learning_rate, weight_decay=1e-5)

# Learning rate schedulers
scheduler_taping = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer_taping, mode='min', factor=0.5, patience=5
)
scheduler_crack = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer_crack, mode='min', factor=0.5, patience=5
)

print("Loss function and optimizers configured:")
print(f"  Loss: Binary Cross Entropy (BCE)")
print(f"  Optimizer: Adam")
print(f"  Learning rate: {learning_rate}")
print(f"  Weight decay: 1e-5")
print(f"  Scheduler: ReduceLROnPlateau (patience=5, factor=0.5)")

# Training and evaluation functions
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time

def dice_coefficient(pred, target, smooth=1e-6):
    """
    Calculate Dice coefficient for binary segmentation.
    
    Args:
        pred: Predicted mask (tensor, values in [0, 1])
        target: Ground truth mask (tensor, values in [0, 1])
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Dice coefficient (scalar)
    """
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    dice = (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    return dice.item()


def iou_score(pred, target, smooth=1e-6):
    """
    Calculate Intersection over Union (IoU) for binary segmentation.
    
    Args:
        pred: Predicted mask (tensor, values in [0, 1])
        target: Ground truth mask (tensor, values in [0, 1])
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        IoU score (scalar)
    """
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou.item()


def train_epoch(model, dataloader, optimizer, criterion, device, prompt_filter=None):
    """
    Train model for one epoch.
    
    Args:
        model: UNet model to train
        dataloader: DataLoader for training data
        optimizer: Optimizer for the model
        criterion: Loss function
        device: Device to run on
        prompt_filter: Filter samples by prompt (e.g., PROMPT_TAPING or PROMPT_CRACK)
        
    Returns:
        Dictionary with training metrics
    """
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0
    num_batches = 0
    num_samples = 0
    
    for batch in tqdm(dataloader, desc="Training", leave=False):
        # Filter by prompt if specified
        if prompt_filter is not None:
            # Create mask for samples with matching prompt
            prompt_mask = torch.tensor([p == prompt_filter for p in batch['prompt']], dtype=torch.bool)
            if not prompt_mask.any():
                continue  # Skip batch if no matching prompts
            
            # Filter batch using boolean indexing
            images = batch['image'][prompt_mask].to(device)
            masks = batch['mask'][prompt_mask].to(device)
        else:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
        
        if images.size(0) == 0:
            continue
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        
        # Calculate loss
        loss = criterion(outputs, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Calculate metrics
        with torch.no_grad():
            # Threshold predictions at 0.5 for metrics
            pred_binary = (outputs > 0.5).float()
            dice = dice_coefficient(pred_binary, masks)
            iou = iou_score(pred_binary, masks)
        
        running_loss += loss.item()
        running_dice += dice
        running_iou += iou
        num_batches += 1
        num_samples += images.size(0)
    
    avg_loss = running_loss / num_batches if num_batches > 0 else 0.0
    avg_dice = running_dice / num_batches if num_batches > 0 else 0.0
    avg_iou = running_iou / num_batches if num_batches > 0 else 0.0
    
    return {
        'loss': avg_loss,
        'dice': avg_dice,
        'iou': avg_iou,
        'num_samples': num_samples
    }


def evaluate(model, dataloader, criterion, device, prompt_filter=None):
    """
    Evaluate model on validation/test set.
    
    Args:
        model: UNet model to evaluate
        dataloader: DataLoader for validation/test data
        criterion: Loss function
        device: Device to run on
        prompt_filter: Filter samples by prompt
        
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0
    num_batches = 0
    num_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            # Filter by prompt if specified
            if prompt_filter is not None:
                prompt_mask = torch.tensor([p == prompt_filter for p in batch['prompt']], dtype=torch.bool)
                if not prompt_mask.any():
                    continue
                
                images = batch['image'][prompt_mask].to(device)
                masks = batch['mask'][prompt_mask].to(device)
            else:
                images = batch['image'].to(device)
                masks = batch['mask'].to(device)
            
            if images.size(0) == 0:
                continue
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            # Calculate metrics
            pred_binary = (outputs > 0.5).float()
            dice = dice_coefficient(pred_binary, masks)
            iou = iou_score(pred_binary, masks)
            
            running_loss += loss.item()
            running_dice += dice
            running_iou += iou
            num_batches += 1
            num_samples += images.size(0)
    
    avg_loss = running_loss / num_batches if num_batches > 0 else 0.0
    avg_dice = running_dice / num_batches if num_batches > 0 else 0.0
    avg_iou = running_iou / num_batches if num_batches > 0 else 0.0
    
    return {
        'loss': avg_loss,
        'dice': avg_dice,
        'iou': avg_iou,
        'num_samples': num_samples
    }

print("✓ Training and evaluation functions defined")
print("  Metrics: Loss (BCE), Dice Coefficient, IoU")


# Training loop for both UNet models
import os
from pathlib import Path

# Training configuration
NUM_EPOCHS = 20
SAVE_DIR = Path("checkpoints")
SAVE_DIR.mkdir(exist_ok=True)

# Training history
history_taping = {
    'train_loss': [], 'train_dice': [], 'train_iou': [],
    'val_loss': [], 'val_dice': [], 'val_iou': []
}
history_crack = {
    'train_loss': [], 'train_dice': [], 'train_iou': [],
    'val_loss': [], 'val_dice': [], 'val_iou': []
}

print("=" * 80)
print("TRAINING TWO UNET MODELS")
print("=" * 80)
print(f"Epochs: {NUM_EPOCHS}")
print(f"Device: {device}")
print(f"Checkpoint directory: {SAVE_DIR}")
print(f"\nModel 1: UNet for '{PROMPT_TAPING}'")
print(f"Model 2: UNet for '{PROMPT_CRACK}'")
print("\nStarting training...\n")

best_val_loss_taping = float('inf')
best_val_loss_crack = float('inf')

for epoch in range(1, NUM_EPOCHS + 1):
    print(f"\n{'='*80}")
    print(f"EPOCH {epoch}/{NUM_EPOCHS}")
    print(f"{'='*80}")
    
    # ===== Train Model 1: Taping Area =====
    print(f"\n[Model 1] Training UNet for '{PROMPT_TAPING}'...")
    train_metrics_taping = train_epoch(
        unet_taping, train_loader, optimizer_taping, criterion, device, 
        prompt_filter=PROMPT_TAPING
    )
    val_metrics_taping = evaluate(
        unet_taping, val_loader, criterion, device, 
        prompt_filter=PROMPT_TAPING
    )
    
    # Update learning rate
    scheduler_taping.step(val_metrics_taping['loss'])
    
    # Save history
    history_taping['train_loss'].append(train_metrics_taping['loss'])
    history_taping['train_dice'].append(train_metrics_taping['dice'])
    history_taping['train_iou'].append(train_metrics_taping['iou'])
    history_taping['val_loss'].append(val_metrics_taping['loss'])
    history_taping['val_dice'].append(val_metrics_taping['dice'])
    history_taping['val_iou'].append(val_metrics_taping['iou'])
    
    print(f"  Train - Loss: {train_metrics_taping['loss']:.4f}, "
          f"Dice: {train_metrics_taping['dice']:.4f}, "
          f"IoU: {train_metrics_taping['iou']:.4f}")
    print(f"  Val   - Loss: {val_metrics_taping['loss']:.4f}, "
          f"Dice: {val_metrics_taping['dice']:.4f}, "
          f"IoU: {val_metrics_taping['iou']:.4f}")
    
    # Save best model
    if val_metrics_taping['loss'] < best_val_loss_taping:
        best_val_loss_taping = val_metrics_taping['loss']
        torch.save({
            'epoch': epoch,
            'model_state_dict': unet_taping.state_dict(),
            'optimizer_state_dict': optimizer_taping.state_dict(),
            'val_loss': val_metrics_taping['loss'],
            'val_dice': val_metrics_taping['dice'],
            'val_iou': val_metrics_taping['iou'],
        }, SAVE_DIR / 'unet_taping_best.pth')
        print(f"  ✓ Saved best model (val_loss: {best_val_loss_taping:.4f})")
    
    # ===== Train Model 2: Crack =====
    print(f"\n[Model 2] Training UNet for '{PROMPT_CRACK}'...")
    train_metrics_crack = train_epoch(
        unet_crack, train_loader, optimizer_crack, criterion, device,
        prompt_filter=PROMPT_CRACK
    )
    val_metrics_crack = evaluate(
        unet_crack, val_loader, criterion, device,
        prompt_filter=PROMPT_CRACK
    )
    
    # Update learning rate
    scheduler_crack.step(val_metrics_crack['loss'])
    
    # Save history
    history_crack['train_loss'].append(train_metrics_crack['loss'])
    history_crack['train_dice'].append(train_metrics_crack['dice'])
    history_crack['train_iou'].append(train_metrics_crack['iou'])
    history_crack['val_loss'].append(val_metrics_crack['loss'])
    history_crack['val_dice'].append(val_metrics_crack['dice'])
    history_crack['val_iou'].append(val_metrics_crack['iou'])
    
    print(f"  Train - Loss: {train_metrics_crack['loss']:.4f}, "
          f"Dice: {train_metrics_crack['dice']:.4f}, "
          f"IoU: {train_metrics_crack['iou']:.4f}")
    print(f"  Val   - Loss: {val_metrics_crack['loss']:.4f}, "
          f"Dice: {val_metrics_crack['dice']:.4f}, "
          f"IoU: {val_metrics_crack['iou']:.4f}")
    
    # Save best model
    if val_metrics_crack['loss'] < best_val_loss_crack:
        best_val_loss_crack = val_metrics_crack['loss']
        torch.save({
            'epoch': epoch,
            'model_state_dict': unet_crack.state_dict(),
            'optimizer_state_dict': optimizer_crack.state_dict(),
            'val_loss': val_metrics_crack['loss'],
            'val_dice': val_metrics_crack['dice'],
            'val_iou': val_metrics_crack['iou'],
        }, SAVE_DIR / 'unet_crack_best.pth')
        print(f"  ✓ Saved best model (val_loss: {best_val_loss_crack:.4f})")

print(f"\n{'='*80}")
print("TRAINING COMPLETE!")
print(f"{'='*80}")
print(f"Best validation loss - Taping model: {best_val_loss_taping:.4f}")
print(f"Best validation loss - Crack model: {best_val_loss_crack:.4f}")
print(f"\nModels saved to: {SAVE_DIR}")