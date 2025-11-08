"""
Training script for CLIPSeg model on prompt-aware segmentation dataset.

This script trains a CLIPSeg model to perform segmentation based on text prompts,
supporting multiple prompts for taping area detection and crack detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
from tqdm import tqdm
import numpy as np
from pathlib import Path
import json
from datetime import datetime
from typing import Dict, Optional, Tuple
import os

# Import data loading functions
from data_load import load_data, PROMPTS_TAPING, PROMPTS_CRACK


class CLIPSegDataCollator:
    """
    Data collator for CLIPSeg that converts dataset format to model input format.
    """
    def __init__(self, processor: CLIPSegProcessor):
        self.processor = processor
    
    def __call__(self, batch: list) -> Dict[str, torch.Tensor]:
        """
        Collate a batch of samples.
        
        Args:
            batch: List of dictionaries with keys 'image', 'mask', 'prompt'
            
        Returns:
            Dictionary with keys 'pixel_values', 'input_ids', 'attention_mask', 'labels'
        """
        images = [item['image'] for item in batch]
        prompts = [item['prompt'] for item in batch]
        masks = [item['mask'] for item in batch]
        
        # Process images and prompts using CLIPSeg processor
        # Convert images from (C, H, W) to PIL or numpy format
        import torchvision.transforms as T
        to_pil = T.ToPILImage()
        
        pil_images = [to_pil(img) for img in images]
        
        # Process with CLIPSeg processor
        inputs = self.processor(
            text=prompts,
            images=pil_images,
            padding=True,
            return_tensors="pt"
        )
        
        # Stack masks: (B, 1, H, W) -> (B, H, W)
        labels = torch.stack([mask.squeeze(0) for mask in masks], dim=0)
        
        # Add labels to inputs
        inputs['labels'] = labels
        
        return inputs


def compute_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    Compute segmentation loss.
    
    Args:
        logits: Model output logits (B, H, W)
        labels: Ground truth masks (B, H, W)
        
    Returns:
        Loss value
    """
    # Resize logits to match labels if needed
    if logits.shape[-2:] != labels.shape[-2:]:
        logits = F.interpolate(
            logits.unsqueeze(1),
            size=labels.shape[-2:],
            mode='bilinear',
            align_corners=False
        ).squeeze(1)
    
    # Binary cross entropy with logits (more stable than sigmoid + BCE)
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    
    return loss


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute evaluation metrics.
    
    Args:
        logits: Model output logits (B, H, W)
        labels: Ground truth masks (B, H, W)
        threshold: Threshold for binarization
        
    Returns:
        Dictionary of metrics
    """
    # Resize logits to match labels if needed
    if logits.shape[-2:] != labels.shape[-2:]:
        logits = F.interpolate(
            logits.unsqueeze(1),
            size=labels.shape[-2:],
            mode='bilinear',
            align_corners=False
        ).squeeze(1)
    
    # Apply sigmoid to get probabilities
    probs = torch.sigmoid(logits)
    
    # Binarize predictions
    preds = (probs > threshold).float()
    targets = (labels > 0.5).float()
    
    # Compute IoU (Intersection over Union)
    intersection = (preds * targets).sum(dim=(1, 2))
    union = preds.sum(dim=(1, 2)) + targets.sum(dim=(1, 2)) - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    mean_iou = iou.mean().item()
    
    # Compute Dice coefficient
    dice = (2 * intersection + 1e-6) / (preds.sum(dim=(1, 2)) + targets.sum(dim=(1, 2)) + 1e-6)
    mean_dice = dice.mean().item()
    
    # Compute pixel accuracy
    correct = (preds == targets).sum(dim=(1, 2))
    total = preds.numel() // preds.shape[0]
    pixel_acc = (correct.float() / total).mean().item()
    
    return {
        'iou': mean_iou,
        'dice': mean_dice,
        'pixel_acc': pixel_acc
    }


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    gradient_accumulation_steps: int = 1
) -> Dict[str, float]:
    """
    Train for one epoch.
    
    Args:
        model: CLIPSeg model
        train_loader: Training data loader
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        gradient_accumulation_steps: Number of steps to accumulate gradients
        
    Returns:
        Dictionary of training metrics
    """
    model.train()
    total_loss = 0.0
    total_metrics = {'iou': 0.0, 'dice': 0.0, 'pixel_acc': 0.0}
    num_batches = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(progress_bar):
        # Move batch to device
        pixel_values = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        outputs = model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Get logits
        logits = outputs.logits  # Shape: (B, H, W) or (B, 1, H, W)
        if logits.ndim == 4 and logits.shape[1] == 1:
            logits = logits.squeeze(1)  # (B, H, W)
        
        # Compute loss
        loss = compute_loss(logits, labels)
        
        # Scale loss for gradient accumulation
        loss = loss / gradient_accumulation_steps
        
        # Backward pass
        loss.backward()
        
        # Update weights
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        
        # Compute metrics
        with torch.no_grad():
            metrics = compute_metrics(logits.detach(), labels.detach())
        
        # Accumulate metrics
        total_loss += loss.item() * gradient_accumulation_steps
        for key in total_metrics:
            total_metrics[key] += metrics[key]
        num_batches += 1
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f"{loss.item() * gradient_accumulation_steps:.4f}",
            'iou': f"{metrics['iou']:.4f}",
            'dice': f"{metrics['dice']:.4f}"
        })
    
    # Average metrics
    avg_loss = total_loss / num_batches
    avg_metrics = {key: val / num_batches for key, val in total_metrics.items()}
    avg_metrics['loss'] = avg_loss
    
    return avg_metrics


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    epoch: int
) -> Dict[str, float]:
    """
    Validate the model.
    
    Args:
        model: CLIPSeg model
        val_loader: Validation data loader
        device: Device to validate on
        epoch: Current epoch number
        
    Returns:
        Dictionary of validation metrics
    """
    model.eval()
    total_loss = 0.0
    total_metrics = {'iou': 0.0, 'dice': 0.0, 'pixel_acc': 0.0}
    num_batches = 0
    
    progress_bar = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]")
    
    with torch.no_grad():
        for batch in progress_bar:
            # Move batch to device
            pixel_values = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            # Get logits
            logits = outputs.logits  # Shape: (B, H, W) or (B, 1, H, W)
            if logits.ndim == 4 and logits.shape[1] == 1:
                logits = logits.squeeze(1)  # (B, H, W)
            
            # Compute loss
            loss = compute_loss(logits, labels)
            
            # Compute metrics
            metrics = compute_metrics(logits, labels)
            
            # Accumulate metrics
            total_loss += loss.item()
            for key in total_metrics:
                total_metrics[key] += metrics[key]
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'iou': f"{metrics['iou']:.4f}",
                'dice': f"{metrics['dice']:.4f}"
            })
    
    # Average metrics
    avg_loss = total_loss / num_batches
    avg_metrics = {key: val / num_batches for key, val in total_metrics.items()}
    avg_metrics['loss'] = avg_loss
    
    return avg_metrics


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    checkpoint_dir: Path,
    is_best: bool = False
):
    """
    Save model checkpoint.
    
    Args:
        model: CLIPSeg model
        optimizer: Optimizer
        epoch: Current epoch
        metrics: Validation metrics
        checkpoint_dir: Directory to save checkpoints
        is_best: Whether this is the best model so far
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    
    # Save latest checkpoint
    latest_path = checkpoint_dir / 'checkpoint_latest.pth'
    torch.save(checkpoint, latest_path)
    
    # Save best checkpoint
    if is_best:
        best_path = checkpoint_dir / 'checkpoint_best.pth'
        torch.save(checkpoint, best_path)
        print(f"✓ Saved best checkpoint (IoU: {metrics['iou']:.4f})")
    
    # Save model in HuggingFace format
    if is_best:
        model_save_dir = checkpoint_dir / 'best_model'
        model.save_pretrained(model_save_dir)
        print(f"✓ Saved best model to {model_save_dir}")


def main():
    """
    Main training function.
    """
    # ============================================================================
    # Configuration
    # ============================================================================
    BATCH_SIZE = 4  # Adjust based on GPU memory (CLIPSeg is memory-intensive)
    NUM_EPOCHS = 20
    LEARNING_RATE = 5e-5
    WEIGHT_DECAY = 1e-4
    GRADIENT_ACCUMULATION_STEPS = 2  # Effective batch size = BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    IMAGE_SIZE = (512, 512)  # (height, width)
    
    # Paths
    CHECKPOINT_DIR = Path("checkpoints/clipseg")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # ============================================================================
    # Load Dataset
    # ============================================================================
    print("\n" + "="*80)
    print("Loading Dataset")
    print("="*80)
    
    train_dataset, val_dataset, test_dataset, train_loader_base, val_loader_base, test_loader_base = load_data(
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        verbose=True
    )
    
    print(f"\nDataset Summary:")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    print(f"  Taping prompts: {len(PROMPTS_TAPING)}")
    print(f"  Crack prompts: {len(PROMPTS_CRACK)}")
    
    # ============================================================================
    # Initialize Model and Processor
    # ============================================================================
    print("\n" + "="*80)
    print("Initializing CLIPSeg Model")
    print("="*80)
    
    model_name = "CIDAS/clipseg-rd64-refined"
    processor = CLIPSegProcessor.from_pretrained(model_name)
    model = CLIPSegForImageSegmentation.from_pretrained(model_name)
    
    # Move model to device
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {model_name}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Device: {device}")
    
    # ============================================================================
    # Create Data Collator and DataLoaders
    # ============================================================================
    print("\n" + "="*80)
    print("Creating DataLoaders")
    print("="*80)
    
    data_collator = CLIPSegDataCollator(processor)
    
    # Recreate DataLoaders with collator
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Set to 0 on Windows to avoid multiprocessing issues
        collate_fn=data_collator,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=data_collator,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    
    # ============================================================================
    # Setup Optimizer and Scheduler
    # ============================================================================
    print("\n" + "="*80)
    print("Setting Up Optimizer and Scheduler")
    print("="*80)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',  # Maximize IoU
        factor=0.5,
        patience=3,
        verbose=True
    )
    
    print(f"  Optimizer: AdamW")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Weight decay: {WEIGHT_DECAY}")
    print(f"  Scheduler: ReduceLROnPlateau (patience=3, factor=0.5)")
    
    # ============================================================================
    # Training Loop
    # ============================================================================
    print("\n" + "="*80)
    print("Starting Training")
    print("="*80)
    
    best_val_iou = 0.0
    train_history = []
    val_history = []
    
    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        print(f"{'='*80}")
        
        # Train
        train_metrics = train_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS
        )
        train_history.append(train_metrics)
        
        # Validate
        val_metrics = validate(
            model=model,
            val_loader=val_loader,
            device=device,
            epoch=epoch
        )
        val_history.append(val_metrics)
        
        # Update learning rate
        scheduler.step(val_metrics['iou'])
        current_lr = optimizer.param_groups[0]['lr']
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, IoU: {train_metrics['iou']:.4f}, Dice: {train_metrics['dice']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, IoU: {val_metrics['iou']:.4f}, Dice: {val_metrics['dice']:.4f}")
        print(f"  Learning Rate: {current_lr:.2e}")
        
        # Save checkpoint
        is_best = val_metrics['iou'] > best_val_iou
        if is_best:
            best_val_iou = val_metrics['iou']
        
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics=val_metrics,
            checkpoint_dir=CHECKPOINT_DIR,
            is_best=is_best
        )
        
        # Save training history
        history = {
            'train': train_history,
            'val': val_history
        }
        with open(CHECKPOINT_DIR / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
    
    # ============================================================================
    # Training Complete
    # ============================================================================
    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print(f"Checkpoints saved to: {CHECKPOINT_DIR}")
    print(f"Best model saved to: {CHECKPOINT_DIR / 'best_model'}")


if __name__ == "__main__":
    main()

