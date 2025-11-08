# ============================================================================
# Comprehensive Evaluation of ClipSEG Model on Validation Data
# ============================================================================

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from torch.utils.data import DataLoader
import warnings

def evaluate_clipseg_model(model, processor, val_dataset, data_collator, device=None):
    """
    Comprehensive evaluation of ClipSEG model on validation data.
    
    Args:
        model: Loaded ClipSEG model
        processor: ClipSEG processor
        val_dataset: Validation dataset
        data_collator: Data collator for batching
        device: Device to run on (auto-detected if None)
        
    Returns:
        Dictionary with all computed metrics
    """
    
    # Set model to evaluation mode
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    
    print("=" * 80)
    print("ClipSEG Model Evaluation on Validation Data")
    print("=" * 80)
    print(f"Model device: {device}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create validation DataLoader
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,  # Adjust based on GPU memory
        shuffle=False,
        num_workers=0,
        collate_fn=data_collator,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"Validation batches: {len(val_loader)}")
    
    # ============================================================================
    # Metrics Computation Functions
    # ============================================================================
    
    def compute_batch_metrics(predictions, targets, threshold=0.5):
        """
        Compute comprehensive metrics for a batch.
        
        Args:
            predictions: Model predictions (B, H, W) - logits or probabilities
            targets: Ground truth masks (B, H, W) - binary
            
        Returns:
            Dictionary of metrics
        """
        # Convert to numpy for sklearn metrics
        if isinstance(predictions, torch.Tensor):
            pred_np = predictions.detach().cpu().numpy()
        else:
            pred_np = predictions
        
        if isinstance(targets, torch.Tensor):
            target_np = targets.detach().cpu().numpy()
        else:
            target_np = targets
        
        # Apply sigmoid if needed (logits)
        if pred_np.max() > 1.0 or pred_np.min() < 0.0:
            pred_probs = 1 / (1 + np.exp(-pred_np))  # Sigmoid
        else:
            pred_probs = pred_np
        
        # Binarize predictions
        pred_binary = (pred_probs > threshold).astype(np.float32)
        target_binary = (target_np > 0.5).astype(np.float32)
        
        # Flatten for per-pixel metrics
        pred_flat = pred_binary.flatten()
        target_flat = target_binary.flatten()
        
        # Compute per-pixel metrics
        accuracy = accuracy_score(target_flat, pred_flat)
        precision = precision_score(target_flat, pred_flat, zero_division=0)
        recall = recall_score(target_flat, pred_flat, zero_division=0)
        f1 = f1_score(target_flat, pred_flat, zero_division=0)
        
        # Compute IoU (Intersection over Union) per sample
        intersection = (pred_binary * target_binary).sum(axis=(1, 2))
        union = pred_binary.sum(axis=(1, 2)) + target_binary.sum(axis=(1, 2)) - intersection
        iou = (intersection + 1e-6) / (union + 1e-6)
        mean_iou = float(iou.mean())
        
        # Compute Dice coefficient per sample
        dice = (2 * intersection + 1e-6) / (pred_binary.sum(axis=(1, 2)) + target_binary.sum(axis=(1, 2)) + 1e-6)
        mean_dice = float(dice.mean())
        
        # Compute pixel accuracy (different from sklearn accuracy - per image)
        pixel_acc = (pred_binary == target_binary).sum(axis=(1, 2)) / target_binary.size
        mean_pixel_acc = float(pixel_acc.mean())
        
        return {
            'iou': mean_iou,
            'dice': mean_dice,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'pixel_accuracy': mean_pixel_acc,
            'per_sample_iou': iou.tolist(),
            'per_sample_dice': dice.tolist()
        }
    
    # ============================================================================
    # Evaluation Loop
    # ============================================================================
    
    all_metrics = {
        'iou': [],
        'dice': [],
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'pixel_accuracy': [],
        'per_sample_iou': [],
        'per_sample_dice': []
    }
    
    total_samples = 0
    prompt_metrics = {
        'segment taping area': {'iou': [], 'dice': [], 'f1': []},
        'segment crack': {'iou': [], 'dice': [], 'f1': []}
    }
    
    print("\nEvaluating on validation set...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(val_loader, desc="Evaluation")):
            try:
                # Move batch to device
                pixel_values = batch['pixel_values'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                # Get prompts for this batch (decode from input_ids)
                prompts = []
                for i in range(input_ids.shape[0]):
                    prompt_text = processor.decode(input_ids[i], skip_special_tokens=True)
                    prompts.append(prompt_text)
                
                # Forward pass
                outputs = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                # Get predictions (logits)
                logits = outputs.logits  # Shape: (B, H, W) or (B, 1, H, W)
                
                # Handle different logit shapes
                if logits.ndim == 4 and logits.shape[1] == 1:
                    logits = logits.squeeze(1)  # (B, H, W)
                
                # Resize logits to match labels if needed
                if logits.shape[-2:] != labels.shape[-2:]:
                    logits = F.interpolate(
                        logits.unsqueeze(1),
                        size=labels.shape[-2:],
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(1)
                
                # Compute metrics for this batch
                batch_metrics = compute_batch_metrics(logits, labels)
                
                # Accumulate metrics
                all_metrics['iou'].append(batch_metrics['iou'])
                all_metrics['dice'].append(batch_metrics['dice'])
                all_metrics['accuracy'].append(batch_metrics['accuracy'])
                all_metrics['precision'].append(batch_metrics['precision'])
                all_metrics['recall'].append(batch_metrics['recall'])
                all_metrics['f1'].append(batch_metrics['f1'])
                all_metrics['pixel_accuracy'].append(batch_metrics['pixel_accuracy'])
                all_metrics['per_sample_iou'].extend(batch_metrics['per_sample_iou'])
                all_metrics['per_sample_dice'].extend(batch_metrics['per_sample_dice'])
                
                # Track metrics by prompt
                for i, prompt in enumerate(prompts):
                    if prompt in prompt_metrics:
                        prompt_metrics[prompt]['iou'].append(batch_metrics['per_sample_iou'][i])
                        prompt_metrics[prompt]['dice'].append(batch_metrics['per_sample_dice'][i])
                        prompt_metrics[prompt]['f1'].append(batch_metrics['f1'])  # Approximate
                
                total_samples += labels.shape[0]
                
            except Exception as e:
                print(f"Error processing batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    # ============================================================================
    # Compute Final Metrics
    # ============================================================================
    
    print("\n" + "=" * 80)
    print("Evaluation Results")
    print("=" * 80)
    
    # Overall metrics
    final_metrics = {
        'Mean IoU (mIOU)': np.mean(all_metrics['iou']),
        'Mean Dice Coefficient': np.mean(all_metrics['dice']),
        'Accuracy': np.mean(all_metrics['accuracy']),
        'Precision': np.mean(all_metrics['precision']),
        'Recall': np.mean(all_metrics['recall']),
        'F1 Score': np.mean(all_metrics['f1']),
        'Pixel Accuracy': np.mean(all_metrics['pixel_accuracy']),
        'Std IoU': np.std(all_metrics['per_sample_iou']),
        'Std Dice': np.std(all_metrics['per_sample_dice']),
    }
    
    print(f"\n📊 Overall Performance Metrics:")
    print(f"{'='*80}")
    for metric_name, metric_value in final_metrics.items():
        print(f"  {metric_name:25s}: {metric_value:.4f}")
    
    # Per-prompt metrics
    print(f"\n📊 Performance by Prompt:")
    print(f"{'='*80}")
    for prompt, metrics in prompt_metrics.items():
        if len(metrics['iou']) > 0:
            print(f"\n  Prompt: '{prompt}'")
            print(f"    Mean IoU:    {np.mean(metrics['iou']):.4f} ± {np.std(metrics['iou']):.4f}")
            print(f"    Mean Dice:   {np.mean(metrics['dice']):.4f} ± {np.std(metrics['dice']):.4f}")
            print(f"    Samples:     {len(metrics['iou'])}")
    
    # Summary statistics
    print(f"\n📊 Summary Statistics:")
    print(f"{'='*80}")
    print(f"  Total samples evaluated: {total_samples}")
    print(f"  Total batches processed: {len(all_metrics['iou'])}")
    print(f"  IoU range: [{np.min(all_metrics['per_sample_iou']):.4f}, {np.max(all_metrics['per_sample_iou']):.4f}]")
    print(f"  Dice range: [{np.min(all_metrics['per_sample_dice']):.4f}, {np.max(all_metrics['per_sample_dice']):.4f}]")
    
    print("\n" + "=" * 80)
    print("Evaluation Complete!")
    print("=" * 80)
    
    # Return all metrics for further analysis
    return {
        'final_metrics': final_metrics,
        'per_prompt_metrics': prompt_metrics,
        'all_metrics': all_metrics,
        'total_samples': total_samples
    }


# ============================================================================
# Main execution (for notebook use)
# ============================================================================

if __name__ == "__main__":
    # This will be called from notebook
    # Ensure model, processor, val_dataset, and data_collator are available
    if 'model' in globals() and 'processor' in globals() and 'val_dataset' in globals() and 'data_collator' in globals():
        results = evaluate_clipseg_model(model, processor, val_dataset, data_collator)
    else:
        print("⚠️  Required variables not found in global scope:")
        print("   - model")
        print("   - processor")
        print("   - val_dataset")
        print("   - data_collator")
        print("\nPlease ensure these are defined before running evaluation.")

