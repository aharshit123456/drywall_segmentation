"""
Data loading module for prompt-aware segmentation.

This module provides functions to load YOLO format datasets and create
PyTorch datasets for training segmentation models with text prompts.
"""

import os
import cv2
import numpy as np
import random
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union, Callable
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn.functional as F

# Configuration constants
RANDOM_SEED = 42

# Multiple prompts for Dataset 1 (Taping Area)
PROMPTS_TAPING = [
    "segment taping area",
    "segment joint/tape",
    "segment drywall seam",
    "segment drywall joint"
]

# Prompts for Dataset 2 (Cracks)
PROMPTS_CRACK = [
    "segment crack",
    "segment wall crack"
]

# Legacy constants for backward compatibility
PROMPT_TAPING = PROMPTS_TAPING[0]
PROMPT_CRACK = PROMPTS_CRACK[0]

# Set random seeds for reproducibility
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


def get_image_size(image_path: Path) -> Tuple[int, int]:
    """
    Get image dimensions from an image file.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Tuple of (height, width)
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    return (img.shape[0], img.shape[1])  # (height, width)


def load_yolo_annotations(annotation_path: Path, image_size: Tuple[int, int], dataset_type: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load YOLO format annotations and create masks.
    Handles both YOLO detection format (bounding boxes) and YOLO segmentation format (polygons).
    
    Args:
        annotation_path: Path to YOLO annotation file (.txt)
        image_size: Tuple of (height, width) for the image
        dataset_type: Either "taping" or "crack" to identify which dataset this is from
        
    Returns:
        Tuple of (taping_mask, crack_mask) as numpy arrays
    """
    taping_mask = np.zeros(image_size, dtype=np.uint8)
    crack_mask = np.zeros(image_size, dtype=np.uint8)
    
    if not annotation_path.exists():
        return taping_mask, crack_mask
    
    with open(annotation_path, 'r') as f:
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
                
            parts = line.split()
            if len(parts) < 3:  # Need at least class_id and one coordinate pair
                continue
            
            class_id = int(float(parts[0]))
            coords = [float(x) for x in parts[1:]]
            
            # Determine format: bounding box (5 values: class x_center y_center width height)
            # or polygon/segmentation (class x1 y1 x2 y2 x3 y3 ...)
            if len(parts) == 5:
                # YOLO detection format (bounding box) - Dataset 1
                x_center, y_center, width, height = map(float, parts[1:5])
                
                # Convert normalized YOLO coordinates to pixel coordinates
                x1 = int((x_center - width/2) * image_size[1])
                y1 = int((y_center - height/2) * image_size[0])
                x2 = int((x_center + width/2) * image_size[1])
                y2 = int((y_center + height/2) * image_size[0])
                
                # Clip coordinates to image bounds
                x1 = max(0, min(x1, image_size[1] - 1))
                y1 = max(0, min(y1, image_size[0] - 1))
                x2 = max(0, min(x2, image_size[1] - 1))
                y2 = max(0, min(y2, image_size[0] - 1))
                
                # Assign to appropriate mask based on dataset type
                if dataset_type == "taping" and class_id == 0:
                    cv2.rectangle(taping_mask, (x1, y1), (x2, y2), 1, -1)
                elif dataset_type == "crack" and class_id == 0:
                    cv2.rectangle(crack_mask, (x1, y1), (x2, y2), 1, -1)
            
            else:
                # YOLO segmentation format (polygon) - Dataset 2
                # Format: class_id x1 y1 x2 y2 x3 y3 ...
                if len(coords) % 2 != 0:
                    continue  # Must have even number of coordinates (x, y pairs)
                
                # Extract polygon points
                polygon_points = []
                for i in range(0, len(coords), 2):
                    x_norm = coords[i]
                    y_norm = coords[i + 1]
                    
                    # Convert normalized coordinates to pixel coordinates
                    x_pixel = int(x_norm * image_size[1])
                    y_pixel = int(y_norm * image_size[0])
                    
                    # Clip to image bounds
                    x_pixel = max(0, min(x_pixel, image_size[1] - 1))
                    y_pixel = max(0, min(y_pixel, image_size[0] - 1))
                    
                    polygon_points.append([x_pixel, y_pixel])
                
                if len(polygon_points) < 3:
                    continue  # Need at least 3 points for a polygon
                
                # Convert to numpy array for cv2.fillPoly
                polygon = np.array([polygon_points], dtype=np.int32)
                
                # Assign to appropriate mask based on dataset type
                if dataset_type == "taping" and class_id == 0:
                    cv2.fillPoly(taping_mask, polygon, 1)
                elif dataset_type == "crack" and class_id == 0:
                    cv2.fillPoly(crack_mask, polygon, 1)
    
    return taping_mask, crack_mask


def create_unified_dataset(dataset1_path: Union[str, Path], dataset2_path: Union[str, Path], verbose: bool = True) -> List[Dict]:
    """
    Create a unified dataset with prompt-aware ground truths.
    
    For each image:
    - If from Dataset 1 (taping): GT for "segment taping area" = actual mask, GT for "segment crack" = empty mask
    - If from Dataset 2 (crack): GT for "segment crack" = actual mask, GT for "segment taping area" = empty mask
    
    Args:
        dataset1_path: Path to drywall taping dataset
        dataset2_path: Path to cracks dataset
        verbose: Whether to print progress information
        
    Returns:
        List of dictionaries, each containing:
        - 'image_path': Path to image
        - 'dataset_source': "taping" or "crack"
        - 'taping_mask': numpy array mask for taping area
        - 'crack_mask': numpy array mask for cracks
        - 'image_size': Tuple of (height, width)
    """
    unified_data = []
    dataset1_path = Path(dataset1_path)
    dataset2_path = Path(dataset2_path)
    
    # Process Dataset 1 (Taping Area)
    if verbose:
        print("Processing Dataset 1 (Taping Area)...")
    for split in ["train", "valid", "test"]:
        images_dir = dataset1_path / split / "images"
        labels_dir = dataset1_path / split / "labels"
        
        if not images_dir.exists() or not labels_dir.exists():
            if verbose:
                print(f"  Skipping {split} split (not found)")
            continue
        
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        if verbose:
            print(f"  Found {len(image_files)} images in {split} split")
        
        for image_path in image_files:
            # Get image size
            try:
                image_size = get_image_size(image_path)
            except Exception as e:
                if verbose:
                    print(f"  Warning: Could not read {image_path}: {e}")
                continue
            
            # Load annotations
            annotation_path = labels_dir / f"{image_path.stem}.txt"
            taping_mask, crack_mask = load_yolo_annotations(annotation_path, image_size, "taping")
            
            # For taping dataset: taping_mask has data, crack_mask should be empty (all zeros)
            unified_data.append({
                'image_path': str(image_path),
                'dataset_source': 'taping',
                'split': split,
                'taping_mask': taping_mask,
                'crack_mask': crack_mask,  # Should be all zeros
                'image_size': image_size
            })
    
    # Process Dataset 2 (Cracks)
    if verbose:
        print("\nProcessing Dataset 2 (Cracks)...")
    for split in ["train", "valid", "test"]:
        images_dir = dataset2_path / split / "images"
        labels_dir = dataset2_path / split / "labels"
        
        if not images_dir.exists() or not labels_dir.exists():
            if verbose:
                print(f"  Skipping {split} split (not found)")
            continue
        
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        if verbose:
            print(f"  Found {len(image_files)} images in {split} split")
        
        for image_path in image_files:
            # Get image size
            try:
                image_size = get_image_size(image_path)
            except Exception as e:
                if verbose:
                    print(f"  Warning: Could not read {image_path}: {e}")
                continue
            
            # Load annotations
            annotation_path = labels_dir / f"{image_path.stem}.txt"
            taping_mask, crack_mask = load_yolo_annotations(annotation_path, image_size, "crack")
            
            # For crack dataset: crack_mask has data, taping_mask should be empty (all zeros)
            unified_data.append({
                'image_path': str(image_path),
                'dataset_source': 'crack',
                'split': split,
                'taping_mask': taping_mask,  # Should be all zeros
                'crack_mask': crack_mask,
                'image_size': image_size
            })
    
    if verbose:
        print(f"\nTotal images in unified dataset: {len(unified_data)}")
    return unified_data


class JointTransform:
    """
    Custom transform class that applies the same transformation to both image and mask.
    Works with stacked tensors where first 3 channels are image and 4th channel is mask.
    """
    def __init__(self, transform_func: Callable):
        self.transform_func = transform_func
    
    def __call__(self, stacked: torch.Tensor) -> torch.Tensor:
        """
        Args:
            stacked: Tensor of shape (4, H, W) where first 3 channels are image, 4th is mask
        
        Returns:
            Transformed tensor of same shape
        """
        return self.transform_func(stacked)


def create_augmentation_transforms(
    dataset_source: str,
    is_training: bool = True,
    image_size: Optional[Tuple[int, int]] = None
) -> Optional[transforms.Compose]:
    """
    Create augmentation transforms specific to dataset source.
    
    Args:
        dataset_source: "taping" or "crack"
        is_training: Whether this is for training (augmentations) or validation/test (minimal/no augmentations)
        image_size: Optional target image size (height, width)
    
    Returns:
        Compose transform or None
    """
    if not is_training:
        # For validation/test, only resize if needed
        if image_size is not None:
            def resize_func(x):
                # x is (4, H, W) - first 3 channels are image, 4th is mask
                x_batch = x.unsqueeze(0)  # (1, 4, H, W)
                image = x_batch[:, :3]  # (1, 3, H, W)
                mask = x_batch[:, 3:4]  # (1, 1, H, W)
                
                # Resize image with bilinear
                image_resized = F.interpolate(image, size=image_size, mode='bilinear', align_corners=False)
                # Resize mask with nearest
                mask_resized = F.interpolate(mask, size=image_size, mode='nearest')
                
                return torch.cat([image_resized, mask_resized], dim=1).squeeze(0)
            
            return transforms.Compose([JointTransform(resize_func)])
        return None
    
    # Training augmentations
    transform_list = []
    
    if dataset_source == "taping":
        # More aggressive augmentations for dataset 1 (taping area)
        transform_list.extend([
            # Random horizontal flip
            JointTransform(lambda x: torch.flip(x, [2]) if random.random() > 0.5 else x),
            
            # Random rotation (-15 to +15 degrees)
            JointTransform(lambda x: _apply_rotation(x, random.uniform(-15, 15)) if random.random() > 0.5 else x),
            
            # Random brightness and contrast adjustment (only for image channels)
            JointTransform(lambda x: _apply_brightness_contrast(x, 
                brightness_factor=random.uniform(0.7, 1.3),
                contrast_factor=random.uniform(0.7, 1.3)) if random.random() > 0.5 else x),
            
            # Random Gaussian blur (only for image channels)
            JointTransform(lambda x: _apply_gaussian_blur(x, kernel_size=3, sigma=random.uniform(0.1, 1.0)) 
                          if random.random() > 0.3 else x),
            
            # Random color jitter (only for image channels)
            JointTransform(lambda x: _apply_color_jitter(x,
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1) if random.random() > 0.5 else x),
        ])
    else:
        # Standard augmentations for dataset 2 (cracks)
        transform_list.extend([
            # Random horizontal flip
            JointTransform(lambda x: torch.flip(x, [2]) if random.random() > 0.5 else x),
            
            # Random rotation (-10 to +10 degrees)
            JointTransform(lambda x: _apply_rotation(x, random.uniform(-10, 10)) if random.random() > 0.5 else x),
            
            # Random brightness adjustment (only for image channels)
            JointTransform(lambda x: _apply_brightness_contrast(x,
                brightness_factor=random.uniform(0.8, 1.2)) if random.random() > 0.5 else x),
        ])
    
    # Resize if specified (should be last)
    if image_size is not None:
        def resize_func(x):
            # x is (4, H, W) - first 3 channels are image, 4th is mask
            x_batch = x.unsqueeze(0)  # (1, 4, H, W)
            image = x_batch[:, :3]  # (1, 3, H, W)
            mask = x_batch[:, 3:4]  # (1, 1, H, W)
            
            # Resize image with bilinear
            image_resized = F.interpolate(image, size=image_size, mode='bilinear', align_corners=False)
            # Resize mask with nearest
            mask_resized = F.interpolate(mask, size=image_size, mode='nearest')
            
            return torch.cat([image_resized, mask_resized], dim=1).squeeze(0)
        
        transform_list.append(JointTransform(resize_func))
    
    if not transform_list:
        return None
    
    return transforms.Compose(transform_list)


def _apply_rotation(stacked: torch.Tensor, angle: float) -> torch.Tensor:
    """Apply rotation to stacked image and mask."""
    angle_rad = np.deg2rad(angle)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    # Create rotation matrix
    theta = torch.tensor([[cos_a, -sin_a, 0],
                          [sin_a, cos_a, 0]], dtype=torch.float32)
    
    # Add batch dimension
    stacked = stacked.unsqueeze(0)
    n_channels, h, w = stacked.shape[1:]
    
    # Create grid
    grid = F.affine_grid(theta.unsqueeze(0), stacked.shape, align_corners=False)
    
    # Apply rotation
    # Use bilinear for image channels, nearest for mask
    image = stacked[:, :3]
    mask = stacked[:, 3:4]
    
    image_rotated = F.grid_sample(image, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    mask_rotated = F.grid_sample(mask, grid, mode='nearest', padding_mode='zeros', align_corners=False)
    
    return torch.cat([image_rotated, mask_rotated], dim=1).squeeze(0)


def _apply_brightness_contrast(stacked: torch.Tensor, brightness_factor: float = 1.0, contrast_factor: float = 1.0) -> torch.Tensor:
    """Apply brightness and contrast adjustment to image channels only."""
    image = stacked[:3]
    mask = stacked[3:4]
    
    # Apply brightness
    image = image * brightness_factor
    image = torch.clamp(image, 0, 1)
    
    # Apply contrast (center around 0.5)
    image = (image - 0.5) * contrast_factor + 0.5
    image = torch.clamp(image, 0, 1)
    
    return torch.cat([image, mask], dim=0)


def _apply_gaussian_blur(stacked: torch.Tensor, kernel_size: int = 3, sigma: float = 1.0) -> torch.Tensor:
    """Apply Gaussian blur to image channels only."""
    image = stacked[:3]
    mask = stacked[3:4]
    
    # Create 2D Gaussian kernel
    kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    kernel = _get_gaussian_kernel_2d(kernel_size, sigma).to(image.device)
    
    # Apply blur to each channel separately
    image = image.unsqueeze(0)  # (1, 3, H, W)
    blurred_channels = []
    for i in range(3):
        channel = image[:, i:i+1]  # (1, 1, H, W)
        blurred = F.conv2d(channel, kernel, padding=kernel_size//2)
        blurred_channels.append(blurred)
    image = torch.cat(blurred_channels, dim=1).squeeze(0)  # (3, H, W)
    
    return torch.cat([image, mask], dim=0)


def _get_gaussian_kernel_2d(kernel_size: int, sigma: float) -> torch.Tensor:
    """Generate 2D Gaussian kernel."""
    coords = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    x, y = torch.meshgrid(coords, coords, indexing='ij')
    g = torch.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return g.view(1, 1, kernel_size, kernel_size)


def _apply_color_jitter(stacked: torch.Tensor, brightness: float = 0.2, contrast: float = 0.2, 
                        saturation: float = 0.2, hue: float = 0.1) -> torch.Tensor:
    """Apply color jitter to image channels only."""
    image = stacked[:3]
    mask = stacked[3:4]
    
    # Convert to HSV-like space for hue and saturation
    # Simplified version: apply random adjustments
    if random.random() > 0.5:
        # Brightness
        factor = 1 + random.uniform(-brightness, brightness)
        image = image * factor
        image = torch.clamp(image, 0, 1)
    
    if random.random() > 0.5:
        # Contrast
        factor = 1 + random.uniform(-contrast, contrast)
        image = (image - 0.5) * factor + 0.5
        image = torch.clamp(image, 0, 1)
    
    return torch.cat([image, mask], dim=0)


def create_unified_splits(unified_data: List[Dict], train_ratio: float = 0.7, val_ratio: float = 0.15, test_ratio: float = 0.15, verbose: bool = True) -> Dict[str, List[Dict]]:
    """
    Create unified train/validation/test splits from the unified dataset.
    Balances datasets to ensure equal representation of taping and crack images.
    
    Args:
        unified_data: List of data dictionaries
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        test_ratio: Proportion for test set
        verbose: Whether to print split information
        
    Returns:
        Dictionary with keys 'train', 'val', 'test' containing lists of data items
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    # Separate by dataset source
    taping_data = [item for item in unified_data if item['dataset_source'] == 'taping']
    crack_data = [item for item in unified_data if item['dataset_source'] == 'crack']
    
    # Shuffle with fixed seed for reproducibility
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    random.shuffle(taping_data)
    random.shuffle(crack_data)
    
    # Balance: use the minimum count to ensure equal representation
    min_count = min(len(taping_data), len(crack_data))
    
    if verbose:
        print(f"\nDataset balance:")
        print(f"  Taping images: {len(taping_data)}")
        print(f"  Crack images: {len(crack_data)}")
        print(f"  Using balanced count: {min_count} per dataset")
        if len(taping_data) != len(crack_data):
            print(f"  Note: {abs(len(taping_data) - len(crack_data))} images will be excluded to balance datasets")
    
    # Use balanced subsets
    taping_data = taping_data[:min_count]
    crack_data = crack_data[:min_count]
    
    # Split each dataset separately
    def split_data(data, train_ratio, val_ratio):
        n_total = len(data)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        return data[:n_train], data[n_train:n_train + n_val], data[n_train + n_val:]
    
    taping_train, taping_val, taping_test = split_data(taping_data, train_ratio, val_ratio)
    crack_train, crack_val, crack_test = split_data(crack_data, train_ratio, val_ratio)
    
    # Combine splits
    train_data = taping_train + crack_train
    val_data = taping_val + crack_val
    test_data = taping_test + crack_test
    
    # Shuffle combined splits
    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)
    
    splits = {
        'train': train_data,
        'val': val_data,
        'test': test_data
    }
    
    if verbose:
        n_total = len(train_data) + len(val_data) + len(test_data)
        print(f"\nData splits (seed={RANDOM_SEED}):")
        print(f"  Train: {len(train_data)} images ({len(train_data)/n_total*100:.1f}%)")
        print(f"  Val:   {len(val_data)} images ({len(val_data)/n_total*100:.1f}%)")
        print(f"  Test:  {len(test_data)} images ({len(test_data)/n_total*100:.1f}%)")
        
        # Print distribution by dataset source
        for split_name, split_data in splits.items():
            taping_count = sum(1 for item in split_data if item['dataset_source'] == 'taping')
            crack_count = sum(1 for item in split_data if item['dataset_source'] == 'crack')
            print(f"\n  {split_name.capitalize()} split:")
            print(f"    Taping images: {taping_count}")
            print(f"    Crack images: {crack_count}")
    
    return splits


class PromptAwareSegmentationDataset(Dataset):
    """
    PyTorch Dataset for prompt-aware segmentation.
    
    Each image appears multiple times in the dataset - once for each relevant prompt.
    For taping images: appears with each taping prompt (3-4 prompts)
    For crack images: appears with each crack prompt (2 prompts)
    The mask returned corresponds to the prompt.
    
    Memory-optimized: stores references to original data items instead of duplicating masks.
    """
    
    def __init__(self, data_list: List[Dict], is_training: bool = True, image_size: Optional[Tuple[int, int]] = None):
        """
        Initialize the dataset.
        
        Args:
            data_list: List of data dictionaries from create_unified_dataset
            is_training: Whether this is training dataset (affects augmentations)
            image_size: Optional target image size (height, width). If None, uses original size.
        """
        # Store original data list (masks are stored once here)
        self.original_data = data_list
        self.entry_list = []  # Lightweight entries with just indices and prompt info
        self.is_training = is_training
        self.image_size = image_size
        
        # Create lightweight entries for each relevant prompt
        # Each entry stores: item_index, prompt, mask_type ('taping' or 'crack')
        for item_idx, item in enumerate(data_list):
            dataset_source = item['dataset_source']
            
            if dataset_source == 'taping':
                # For taping images: use all taping prompts
                for prompt in PROMPTS_TAPING:
                    self.entry_list.append({
                        'item_idx': item_idx,
                        'prompt': prompt,
                        'mask_type': 'taping',
                        'dataset_source': dataset_source
                    })
                # Also add crack prompts with empty masks (for negative examples)
                for prompt in PROMPTS_CRACK:
                    self.entry_list.append({
                        'item_idx': item_idx,
                        'prompt': prompt,
                        'mask_type': 'crack',  # Should be empty for taping images
                        'dataset_source': dataset_source
                    })
            else:  # crack
                # For crack images: use all crack prompts
                for prompt in PROMPTS_CRACK:
                    self.entry_list.append({
                        'item_idx': item_idx,
                        'prompt': prompt,
                        'mask_type': 'crack',
                        'dataset_source': dataset_source
                    })
                # Also add taping prompts with empty masks (for negative examples)
                for prompt in PROMPTS_TAPING:
                    self.entry_list.append({
                        'item_idx': item_idx,
                        'prompt': prompt,
                        'mask_type': 'taping',  # Should be empty for crack images
                        'dataset_source': dataset_source
                    })
    
    def __len__(self) -> int:
        return len(self.entry_list)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Returns:
            Dictionary with keys:
            - 'image': torch.Tensor of shape (3, H, W) in range [0, 1]
            - 'mask': torch.Tensor of shape (1, H, W) in range [0, 1]
            - 'prompt': str, the text prompt
        """
        entry = self.entry_list[idx]
        item = self.original_data[entry['item_idx']]
        
        # Load image
        image_path = Path(item['image_path'])
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask based on mask_type
        if entry['mask_type'] == 'taping':
            mask = item['taping_mask'].copy()
        else:  # 'crack'
            mask = item['crack_mask'].copy()
        
        # Convert to tensors
        # Image: (H, W, 3) -> (3, H, W), normalize to [0, 1]
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Mask: (H, W) -> (1, H, W), normalize to [0, 1]
        mask = torch.from_numpy(mask).unsqueeze(0).float()
        
        # Get dataset-specific augmentation transform (includes resize if image_size is specified)
        transform = create_augmentation_transforms(
            dataset_source=entry['dataset_source'],
            is_training=self.is_training,
            image_size=self.image_size
        )
        
        # Apply transforms if provided
        if transform is not None:
            # Stack image and mask for joint transformation
            stacked = torch.cat([image, mask], dim=0)
            stacked = transform(stacked)
            image = stacked[:3]
            mask = stacked[3:4]
        
        return {
            'image': image,
            'mask': mask,
            'prompt': entry['prompt']
        }


def get_default_paths(base_dir: Optional[Union[str, Path]] = None) -> Tuple[Path, Path]:
    """
    Get default dataset paths.
    
    Args:
        base_dir: Base directory. If None, uses current working directory.
        
    Returns:
        Tuple of (dataset1_path, dataset2_path)
    """
    if base_dir is None:
        base_dir = Path.cwd()
    else:
        base_dir = Path(base_dir)
    
    dataset1_path = base_dir / "data" / "Drywall-Join-Detect-2"
    dataset2_path = base_dir / "data" / "cracks-1"
    
    return dataset1_path, dataset2_path


def create_datasets(
    dataset1_path: Optional[Union[str, Path]] = None,
    dataset2_path: Optional[Union[str, Path]] = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    image_size: Optional[Tuple[int, int]] = None,
    verbose: bool = True
) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Create train, validation, and test datasets.
    
    Args:
        dataset1_path: Path to drywall taping dataset. If None, uses default.
        dataset2_path: Path to cracks dataset. If None, uses default.
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        test_ratio: Proportion for test set
        image_size: Optional target image size (height, width). If None, uses original size.
        verbose: Whether to print progress information
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    # Get default paths if not provided
    if dataset1_path is None or dataset2_path is None:
        d1_path, d2_path = get_default_paths()
        if dataset1_path is None:
            dataset1_path = d1_path
        if dataset2_path is None:
            dataset2_path = d2_path
    
    if verbose:
        print("Creating unified dataset with prompt-aware ground truths...")
    
    # Create unified dataset
    unified_data = create_unified_dataset(dataset1_path, dataset2_path, verbose=verbose)
    
    # Create splits
    splits = create_unified_splits(unified_data, train_ratio, val_ratio, test_ratio, verbose=verbose)
    
    # Create PyTorch datasets with dataset-specific augmentations
    train_dataset = PromptAwareSegmentationDataset(splits['train'], is_training=True, image_size=image_size)
    val_dataset = PromptAwareSegmentationDataset(splits['val'], is_training=False, image_size=image_size)
    test_dataset = PromptAwareSegmentationDataset(splits['test'], is_training=False, image_size=image_size)
    
    if verbose:
        print(f"\nDatasets created:")
        print(f"  Train samples: {len(train_dataset)}")
        print(f"  Val samples: {len(val_dataset)}")
        print(f"  Test samples: {len(test_dataset)}")
        print(f"  Taping prompts: {len(PROMPTS_TAPING)} ({', '.join(PROMPTS_TAPING)})")
        print(f"  Crack prompts: {len(PROMPTS_CRACK)} ({', '.join(PROMPTS_CRACK)})")
        print(f"  (Each image appears with multiple prompts)")
    
    return train_dataset, val_dataset, test_dataset


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int = 8,
    num_workers: Optional[int] = None,
    pin_memory: Optional[bool] = None,
    verbose: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for train, validation, and test datasets.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset
        batch_size: Batch size for all dataloaders
        num_workers: Number of worker processes. If None, auto-detects (0 on Windows, 4 otherwise)
        pin_memory: Whether to pin memory. If None, auto-detects based on CUDA availability
        verbose: Whether to print dataloader information
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    import platform
    
    # Auto-detect num_workers if not provided
    if num_workers is None:
        if platform.system() == 'Windows':
            num_workers = 0
            if verbose:
                print("⚠️  Windows detected: Setting num_workers=0 to avoid multiprocessing hangs")
        else:
            num_workers = 4
    
    # Auto-detect pin_memory if not provided
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    if verbose:
        print(f"\nDataLoaders created:")
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Val batches: {len(val_loader)}")
        print(f"  Test batches: {len(test_loader)}")
        print(f"  Batch size: {batch_size}")
        print(f"  num_workers: {num_workers}")
        print(f"  pin_memory: {pin_memory}")
    
    return train_loader, val_loader, test_loader


# Main function for easy import
def load_data(
    dataset1_path: Optional[Union[str, Path]] = None,
    dataset2_path: Optional[Union[str, Path]] = None,
    batch_size: int = 8,
    image_size: Optional[Tuple[int, int]] = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: Optional[int] = None,
    verbose: bool = True
) -> Tuple[Dataset, Dataset, Dataset, DataLoader, DataLoader, DataLoader]:
    """
    Main function to load datasets and create dataloaders.
    
    Args:
        dataset1_path: Path to drywall taping dataset. If None, uses default.
        dataset2_path: Path to cracks dataset. If None, uses default.
        batch_size: Batch size for dataloaders
        image_size: Optional target image size (height, width). If None, uses original size.
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        test_ratio: Proportion for test set
        num_workers: Number of worker processes. If None, auto-detects.
        verbose: Whether to print progress information
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset, val_dataset, test_dataset = create_datasets(
        dataset1_path=dataset1_path,
        dataset2_path=dataset2_path,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        image_size=image_size,
        verbose=verbose
    )
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        verbose=verbose
    )
    
    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader


# If run as script, execute the original functionality
if __name__ == "__main__":
    # Get default paths
    dataset1_path, dataset2_path = get_default_paths()
    
    # Create datasets and dataloaders
    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = load_data(
        dataset1_path=dataset1_path,
        dataset2_path=dataset2_path,
        verbose=True
    )
    
    print("\n✓ Data loading complete!")
    print(f"  Taping prompts ({len(PROMPTS_TAPING)}): {', '.join([f\"'{p}'\" for p in PROMPTS_TAPING])}")
    print(f"  Crack prompts ({len(PROMPTS_CRACK)}): {', '.join([f\"'{p}'\" for p in PROMPTS_CRACK])}")
