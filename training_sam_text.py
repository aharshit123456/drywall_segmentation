"""
Training script for SAM (Segment Anything Model) with text prompt support.

This script integrates CLIP text encoder with SAM to enable text-guided segmentation.
It fine-tunes the model on your prompt-aware dataset.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from pathlib import Path
import json
from typing import Dict, Optional, Tuple
import cv2

# SAM imports
try:
    from segment_anything import sam_model_registry, SamPredictor
    from segment_anything.modeling import Sam
except ImportError:
    print("Please install segment-anything: pip install git+https://github.com/facebookresearch/segment-anything.git")
    raise

# CLIP imports
try:
    import clip
except ImportError:
    print("Please install clip: pip install git+https://github.com/openai/CLIP.git")
    raise

# Import data loading functions
from data_load import load_data, PROMPTS_TAPING, PROMPTS_CRACK


class CLIPTextEncoder(nn.Module):
    """
    Wrapper for CLIP text encoder.
    """
    def __init__(self, clip_model_name: str = "ViT-B/32", device: str = "cuda"):
        super().__init__()
        self.device = device
        self.clip_model, self.preprocess = clip.load(clip_model_name, device=device)
        self.clip_model.eval()  # Freeze CLIP initially
        
        # Get text embedding dimension
        with torch.no_grad():
            dummy_text = clip.tokenize(["dummy"]).to(device)
            dummy_embed = self.clip_model.encode_text(dummy_text)
            self.text_embed_dim = dummy_embed.shape[1]
    
    def encode_text(self, text_prompts: list) -> torch.Tensor:
        """
        Encode text prompts to embeddings.
        
        Args:
            text_prompts: List of text strings
            
        Returns:
            Text embeddings (B, text_embed_dim)
        """
        # Tokenize text
        text_tokens = clip.tokenize(text_prompts, truncate=True).to(self.device)
        
        # Encode
        with torch.no_grad() if not self.training else torch.enable_grad():
            text_embeds = self.clip_model.encode_text(text_tokens)
        
        return text_embeds


class TextSAMFusion(nn.Module):
    """
    Fusion module that combines SAM image features with CLIP text embeddings.
    """
    def __init__(self, image_feat_dim: int, text_embed_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.image_feat_dim = image_feat_dim
        self.text_embed_dim = text_embed_dim
        self.hidden_dim = hidden_dim
        
        # Project text embeddings to match image feature space
        self.text_proj = nn.Sequential(
            nn.Linear(text_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, image_feat_dim)
        )
        
        # Cross-attention for fusion
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=image_feat_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(image_feat_dim, image_feat_dim),
            nn.LayerNorm(image_feat_dim),
            nn.GELU()
        )
    
    def forward(self, image_features: torch.Tensor, text_embeds: torch.Tensor) -> torch.Tensor:
        """
        Fuse image features with text embeddings.
        
        Args:
            image_features: (B, H*W, C) or (B, C, H, W) - SAM image encoder output
            text_embeds: (B, text_embed_dim) - CLIP text embeddings
            
        Returns:
            Fused features (B, H*W, C) or (B, C, H, W)
        """
        # Project text embeddings
        text_proj = self.text_proj(text_embeds)  # (B, image_feat_dim)
        
        # Handle different image feature shapes
        if image_features.ndim == 4:  # (B, C, H, W)
            B, C, H, W = image_features.shape
            image_features = image_features.flatten(2).transpose(1, 2)  # (B, H*W, C)
        else:  # Already (B, H*W, C)
            B, HW, C = image_features.shape
        
        # Expand text embeddings for cross-attention
        text_query = text_proj.unsqueeze(1)  # (B, 1, C)
        
        # Cross-attention: image features attend to text
        fused_features, _ = self.cross_attn(
            query=image_features,
            key=text_query,
            value=text_query
        )
        
        # Add residual connection
        fused_features = fused_features + image_features
        
        # Output projection
        fused_features = self.output_proj(fused_features)
        
        # Reshape back if needed
        if image_features.ndim == 3:  # Was (B, H*W, C)
            # Reshape to (B, C, H, W) - need to infer H, W
            # For now, keep as (B, H*W, C) and let SAM decoder handle it
            pass
        
        return fused_features


class TextGuidedSAM(nn.Module):
    """
    SAM model with text prompt support via CLIP integration.
    """
    def __init__(
        self,
        sam_checkpoint: str,
        sam_model_type: str = "vit_b",
        clip_model_name: str = "ViT-B/32",
        device: str = "cuda",
        freeze_image_encoder: bool = True,
        freeze_text_encoder: bool = True
    ):
        super().__init__()
        self.device = device
        self.sam_model_type = sam_model_type
        
        # Load SAM model
        sam = sam_model_registry[sam_model_type](checkpoint=sam_checkpoint)
        sam.to(device)
        
        # Extract SAM components
        self.image_encoder = sam.image_encoder
        self.mask_decoder = sam.mask_decoder
        self.prompt_encoder = sam.prompt_encoder
        
        # Freeze image encoder if specified
        if freeze_image_encoder:
            for param in self.image_encoder.parameters():
                param.requires_grad = False
            self.image_encoder.eval()
        
        # Initialize CLIP text encoder
        self.text_encoder = CLIPTextEncoder(clip_model_name, device)
        if freeze_text_encoder:
            for param in self.text_encoder.parameters():
                param.requires_grad = False
        
        # Get feature dimensions
        # SAM image encoder output dimension depends on model type
        if sam_model_type == "vit_b":
            image_feat_dim = 768
        elif sam_model_type == "vit_l":
            image_feat_dim = 1024
        elif sam_model_type == "vit_h":
            image_feat_dim = 1280
        else:
            raise ValueError(f"Unknown SAM model type: {sam_model_type}")
        
        text_embed_dim = self.text_encoder.text_embed_dim
        
        # Initialize fusion module
        self.fusion = TextSAMFusion(image_feat_dim, text_embed_dim)
        
        # Store original mask decoder forward for reference
        self._original_mask_decoder_forward = self.mask_decoder.forward
    
    def forward(
        self,
        images: torch.Tensor,
        text_prompts: list,
        multimask_output: bool = False
    ) -> torch.Tensor:
        """
        Forward pass with text prompts.
        
        Args:
            images: Input images (B, 3, H, W) in range [0, 1]
            text_prompts: List of text prompt strings (length B)
            multimask_output: Whether to output multiple masks
            
        Returns:
            Segmentation masks (B, 1, H, W) or (B, N, H, W) if multimask_output
        """
        B = images.shape[0]
        
        # Encode images with SAM image encoder
        with torch.set_grad_enabled(self.image_encoder.training):
            image_embeddings = self.image_encoder(images)  # (B, C, H', W')
        
        # Encode text prompts with CLIP
        text_embeds = self.text_encoder.encode_text(text_prompts)  # (B, text_embed_dim)
        
        # Fuse image and text features
        # Reshape image embeddings for fusion
        B, C, H, W = image_embeddings.shape
        image_features_flat = image_embeddings.flatten(2).transpose(1, 2)  # (B, H*W, C)
        
        fused_features = self.fusion(image_features_flat, text_embeds)  # (B, H*W, C)
        
        # Reshape back to (B, C, H, W)
        fused_embeddings = fused_features.transpose(1, 2).reshape(B, C, H, W)
        
        # Use SAM mask decoder with fused embeddings
        # Create dummy point prompts (center of image)
        image_size = images.shape[-2:]
        point_coords = torch.tensor(
            [[image_size[1] // 2, image_size[0] // 2]] * B,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(1)  # (B, 1, 2)
        
        point_labels = torch.ones(B, 1, dtype=torch.long, device=self.device)
        
        # Encode prompts
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=(point_coords, point_labels),
            boxes=None,
            masks=None,
        )
        
        # Decode masks using fused embeddings
        low_res_masks, iou_predictions = self.mask_decoder(
            image_embeddings=fused_embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
        )
        
        # Upsample masks to original image size
        masks = F.interpolate(
            low_res_masks,
            size=image_size,
            mode="bilinear",
            align_corners=False,
        )
        
        return masks


def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """
    Compute Dice loss.
    
    Args:
        pred: Predictions (B, 1, H, W)
        target: Targets (B, 1, H, W)
        smooth: Smoothing factor
        
    Returns:
        Dice loss
    """
    pred_flat = pred.contiguous().view(pred.shape[0], -1)
    target_flat = target.contiguous().view(target.shape[0], -1)
    
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    
    dice = (2 * intersection + smooth) / (union + smooth)
    return 1 - dice.mean()


def compute_loss(pred_masks: torch.Tensor, target_masks: torch.Tensor) -> torch.Tensor:
    """
    Compute combined loss for segmentation.
    
    Args:
        pred_masks: Predicted masks (B, 1, H, W) - logits
        target_masks: Target masks (B, 1, H, W) - binary
        
    Returns:
        Combined loss
    """
    # Resize predictions to match targets if needed
    if pred_masks.shape[-2:] != target_masks.shape[-2:]:
        pred_masks = F.interpolate(
            pred_masks,
            size=target_masks.shape[-2:],
            mode='bilinear',
            align_corners=False
        )
    
    # Apply sigmoid to get probabilities
    pred_probs = torch.sigmoid(pred_masks)
    
    # Binary cross entropy loss
    bce_loss = F.binary_cross_entropy(pred_probs, target_masks)
    
    # Dice loss
    dice = dice_loss(pred_probs, target_masks)
    
    # Combined loss
    total_loss = bce_loss + dice
    
    return total_loss


def compute_metrics(pred_masks: torch.Tensor, target_masks: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute evaluation metrics.
    
    Args:
        pred_masks: Predicted masks (B, 1, H, W) - logits
        target_masks: Target masks (B, 1, H, W) - binary
        threshold: Threshold for binarization
        
    Returns:
        Dictionary of metrics
    """
    # Resize predictions to match targets if needed
    if pred_masks.shape[-2:] != target_masks.shape[-2:]:
        pred_masks = F.interpolate(
            pred_masks,
            size=target_masks.shape[-2:],
            mode='bilinear',
            align_corners=False
        )
    
    # Apply sigmoid and binarize
    pred_probs = torch.sigmoid(pred_masks)
    pred_binary = (pred_probs > threshold).float()
    target_binary = (target_masks > 0.5).float()
    
    # Compute IoU
    intersection = (pred_binary * target_binary).sum(dim=(1, 2, 3))
    union = pred_binary.sum(dim=(1, 2, 3)) + target_binary.sum(dim=(1, 2, 3)) - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    mean_iou = iou.mean().item()
    
    # Compute Dice
    dice = (2 * intersection + 1e-6) / (pred_binary.sum(dim=(1, 2, 3)) + target_binary.sum(dim=(1, 2, 3)) + 1e-6)
    mean_dice = dice.mean().item()
    
    # Pixel accuracy
    correct = (pred_binary == target_binary).sum(dim=(1, 2, 3))
    total = pred_binary.numel() // pred_binary.shape[0]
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
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_metrics = {'iou': 0.0, 'dice': 0.0, 'pixel_acc': 0.0}
    num_batches = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(progress_bar):
        # Get batch data
        images = batch['image'].to(device)  # (B, 3, H, W)
        masks = batch['mask'].to(device)  # (B, 1, H, W)
        prompts = batch['prompt']  # List of strings
        
        # Forward pass
        pred_masks = model(images, prompts, multimask_output=False)  # (B, 1, H, W)
        
        # Compute loss
        loss = compute_loss(pred_masks, masks)
        loss = loss / gradient_accumulation_steps
        
        # Backward pass
        loss.backward()
        
        # Update weights
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        
        # Compute metrics
        with torch.no_grad():
            metrics = compute_metrics(pred_masks.detach(), masks.detach())
        
        # Accumulate
        total_loss += loss.item() * gradient_accumulation_steps
        for key in total_metrics:
            total_metrics[key] += metrics[key]
        num_batches += 1
        
        # Update progress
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
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    total_metrics = {'iou': 0.0, 'dice': 0.0, 'pixel_acc': 0.0}
    num_batches = 0
    
    progress_bar = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]")
    
    with torch.no_grad():
        for batch in progress_bar:
            # Get batch data
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            prompts = batch['prompt']
            
            # Forward pass
            pred_masks = model(images, prompts, multimask_output=False)
            
            # Compute loss
            loss = compute_loss(pred_masks, masks)
            
            # Compute metrics
            metrics = compute_metrics(pred_masks, masks)
            
            # Accumulate
            total_loss += loss.item()
            for key in total_metrics:
                total_metrics[key] += metrics[key]
            num_batches += 1
            
            # Update progress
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
    """Save model checkpoint."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    
    # Save latest
    latest_path = checkpoint_dir / 'checkpoint_latest.pth'
    torch.save(checkpoint, latest_path)
    
    # Save best
    if is_best:
        best_path = checkpoint_dir / 'checkpoint_best.pth'
        torch.save(checkpoint, best_path)
        print(f"✓ Saved best checkpoint (IoU: {metrics['iou']:.4f})")


def main():
    """Main training function."""
    # ============================================================================
    # Configuration
    # ============================================================================
    SAM_CHECKPOINT = "sam_vit_b_01ec64.pth"  # Path to SAM checkpoint
    SAM_MODEL_TYPE = "vit_b"  # Options: "vit_b", "vit_l", "vit_h"
    CLIP_MODEL_NAME = "ViT-B/32"  # Options: "ViT-B/32", "ViT-L/14"
    
    BATCH_SIZE = 2  # Very small due to SAM's memory requirements
    NUM_EPOCHS = 20
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch size = 8
    IMAGE_SIZE = (1024, 1024)  # SAM's native resolution
    
    # Freezing strategy
    FREEZE_IMAGE_ENCODER = True  # Start with frozen, unfreeze later
    FREEZE_TEXT_ENCODER = True  # Keep CLIP frozen
    
    # Paths
    CHECKPOINT_DIR = Path("checkpoints/sam_text")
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
    
    train_dataset, val_dataset, test_dataset, _, _, _ = load_data(
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        verbose=True
    )
    
    # Create DataLoaders (without collator, we handle batching directly)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Windows compatibility
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"\nDataset Summary:")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    
    # ============================================================================
    # Initialize Model
    # ============================================================================
    print("\n" + "="*80)
    print("Initializing Text-Guided SAM Model")
    print("="*80)
    
    if not Path(SAM_CHECKPOINT).exists():
        print(f"ERROR: SAM checkpoint not found at {SAM_CHECKPOINT}")
        print("Please download SAM checkpoint:")
        print(f"  wget https://dl.fbaipublicfiles.com/segment_anything/{SAM_CHECKPOINT}")
        return
    
    model = TextGuidedSAM(
        sam_checkpoint=SAM_CHECKPOINT,
        sam_model_type=SAM_MODEL_TYPE,
        clip_model_name=CLIP_MODEL_NAME,
        device=str(device),
        freeze_image_encoder=FREEZE_IMAGE_ENCODER,
        freeze_text_encoder=FREEZE_TEXT_ENCODER
    )
    
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Configuration:")
    print(f"  SAM Model: {SAM_MODEL_TYPE}")
    print(f"  CLIP Model: {CLIP_MODEL_NAME}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Image encoder frozen: {FREEZE_IMAGE_ENCODER}")
    print(f"  Text encoder frozen: {FREEZE_TEXT_ENCODER}")
    
    # ============================================================================
    # Setup Optimizer
    # ============================================================================
    print("\n" + "="*80)
    print("Setting Up Optimizer")
    print("="*80)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=3,
        verbose=True
    )
    
    print(f"  Optimizer: AdamW")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Weight decay: {WEIGHT_DECAY}")
    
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
        
        # Print summary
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
        
        # Save history
        history = {'train': train_history, 'val': val_history}
        with open(CHECKPOINT_DIR / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
    
    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print(f"Checkpoints saved to: {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()

