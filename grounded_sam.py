"""
Grounded SAM: Text-guided segmentation using Grounding DINO + SAM.

This implementation uses:
1. Grounding DINO: Detects objects based on text prompts, outputs bounding boxes
2. SAM: Uses bounding boxes as prompts to generate segmentation masks

This is a more established approach than direct text-SAM integration.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import matplotlib.pyplot as plt
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Try to import Grounding DINO
try:
    from groundingdino.util.inference import load_model, load_image, predict, annotate
    from groundingdino.util import box_ops
    GROUNDING_DINO_AVAILABLE = True
except ImportError:
    GROUNDING_DINO_AVAILABLE = False
    print("Warning: Grounding DINO not available. Install with:")
    print("  pip install groundingdino-py")

# Try to import SAM
try:
    from ultralytics import SAM
    SAM_AVAILABLE = True
except ImportError:
    try:
        from segment_anything import sam_model_registry, SamPredictor
        SAM_AVAILABLE = True
        SAM_ULTRA = False
    except ImportError:
        SAM_AVAILABLE = False
        print("Warning: SAM not available. Install with:")
        print("  pip install ultralytics")
        print("  OR")
        print("  pip install git+https://github.com/facebookresearch/segment-anything.git")


class GroundedSAM:
    """
    Grounded SAM: Combines Grounding DINO (text-to-box) with SAM (box-to-mask).
    """
    
    def __init__(
        self,
        grounding_dino_config: Optional[str] = None,
        grounding_dino_checkpoint: Optional[str] = None,
        sam_model_path: Optional[str] = None,
        sam_model_type: str = "sam2.1_b",
        device: Optional[str] = None
    ):
        """
        Initialize Grounded SAM.
        
        Args:
            grounding_dino_config: Path to Grounding DINO config file
            grounding_dino_checkpoint: Path to Grounding DINO checkpoint
            sam_model_path: Path to SAM model (e.g., "sam2.1_b.pt" for Ultralytics)
            sam_model_type: SAM model type (for ultralytics: "sam2.1_b", "sam2.1_l", "sam2.1_t")
            device: Device to use ('cuda' or 'cpu')
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize Grounding DINO
        if GROUNDING_DINO_AVAILABLE:
            if grounding_dino_config is None or grounding_dino_checkpoint is None:
                print("Warning: Grounding DINO config/checkpoint not provided.")
                print("Attempting to use default paths...")
                # Try default paths
                grounding_dino_config = grounding_dino_config or "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
                grounding_dino_checkpoint = grounding_dino_checkpoint or "groundingdino_swint_ogc.pth"
            
            try:
                self.grounding_model = load_model(grounding_dino_config, grounding_dino_checkpoint, device=self.device)
                self.use_grounding_dino = True
                print("✓ Grounding DINO loaded successfully")
            except Exception as e:
                print(f"Failed to load Grounding DINO: {e}")
                print("Falling back to simple box generation...")
                self.use_grounding_dino = False
        else:
            self.use_grounding_dino = False
            print("Grounding DINO not available, using fallback method")
        
        # Initialize SAM
        if SAM_AVAILABLE:
            try:
                # Try Ultralytics SAM first (simpler)
                if sam_model_path:
                    self.sam_model = SAM(sam_model_path)
                    self.sam_predictor = None
                    self.use_ultralytics_sam = True
                    print(f"✓ Ultralytics SAM loaded: {sam_model_path}")
                else:
                    # Try to use default Ultralytics SAM
                    try:
                        self.sam_model = SAM("sam2.1_b.pt")  # Will download if needed
                        self.sam_predictor = None
                        self.use_ultralytics_sam = True
                        print("✓ Ultralytics SAM loaded (default)")
                    except:
                        # Fall back to original SAM
                        raise ImportError("Need SAM model path")
            except Exception as e:
                print(f"Ultralytics SAM failed: {e}")
                print("Trying original SAM implementation...")
                try:
                    if sam_model_path is None:
                        sam_model_path = "sam_vit_h_4b8939.pth"
                        sam_model_type = "vit_h"
                    
                    sam = sam_model_registry[sam_model_type](checkpoint=sam_model_path)
                    sam.to(device=self.device)
                    self.sam_predictor = SamPredictor(sam)
                    self.sam_model = None
                    self.use_ultralytics_sam = False
                    print("✓ Original SAM loaded")
                except Exception as e2:
                    print(f"Failed to load SAM: {e2}")
                    raise
        else:
            raise ImportError("SAM is required but not available")
    
    def detect_boxes(
        self,
        image: np.ndarray,
        text_prompt: str,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25
    ) -> Tuple[np.ndarray, List[float], List[str]]:
        """
        Detect bounding boxes using Grounding DINO.
        
        Args:
            image: Input image (numpy array, BGR format)
            text_prompt: Text description (e.g., "crack", "taping area")
            box_threshold: Confidence threshold for boxes
            text_threshold: Confidence threshold for text matching
            
        Returns:
            Tuple of (boxes, scores, labels)
            boxes: (N, 4) array in format [x1, y1, x2, y2] (normalized 0-1)
            scores: List of confidence scores
            labels: List of labels
        """
        if self.use_grounding_dino:
            # Use Grounding DINO
            image_source, image = load_image(image)
            boxes, logits, phrases = predict(
                model=self.grounding_model,
                image=image,
                caption=text_prompt,
                box_threshold=box_threshold,
                text_threshold=text_threshold
            )
            
            # Convert boxes to pixel coordinates
            H, W, _ = image_source.shape
            boxes_denorm = box_ops.box_cxcywh_to_xyxy(boxes) * torch.tensor([W, H, W, H])
            boxes_pixel = boxes_denorm.numpy()
            
            return boxes_pixel, logits.tolist(), phrases
        else:
            # Fallback: return full image as box
            H, W = image.shape[:2]
            boxes = np.array([[0, 0, W, H]], dtype=np.float32)
            scores = [1.0]
            labels = [text_prompt]
            return boxes, scores, labels
    
    def segment_from_boxes(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        multimask_output: bool = False
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        Generate segmentation masks from bounding boxes using SAM.
        
        Args:
            image: Input image (numpy array, RGB or BGR)
            boxes: Bounding boxes (N, 4) in format [x1, y1, x2, y2] (pixel coordinates)
            multimask_output: Whether to output multiple masks per box
            
        Returns:
            Tuple of (masks, scores)
            masks: List of binary masks (H, W)
            scores: List of mask quality scores
        """
        all_masks = []
        all_scores = []
        
        if self.use_ultralytics_sam:
            # Use Ultralytics SAM
            # Convert image to PIL if needed
            if isinstance(image, np.ndarray):
                if image.shape[2] == 3 and image.dtype == np.uint8:
                    # Assume BGR, convert to RGB
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                else:
                    image_rgb = image
                pil_image = Image.fromarray(image_rgb)
            else:
                pil_image = image
            
            # Process each box
            for box in boxes:
                x1, y1, x2, y2 = box.astype(int)
                
                # Create box prompt in format [x1, y1, x2, y2]
                box_prompt = [[x1, y1, x2, y2]]
                
                try:
                    # Run SAM with box prompt
                    results = self.sam_model.predict(
                        source=pil_image,
                        bboxes=box_prompt,
                        verbose=False
                    )
                    
                    # Extract masks from results
                    if results and len(results) > 0:
                        result = results[0]
                        if hasattr(result, 'masks') and result.masks is not None:
                            masks = result.masks.data.cpu().numpy()  # (N, H, W)
                            for mask in masks:
                                all_masks.append(mask.astype(np.uint8) * 255)
                                all_scores.append(1.0)  # Ultralytics doesn't provide scores
                        else:
                            # No masks found
                            H, W = image.shape[:2]
                            all_masks.append(np.zeros((H, W), dtype=np.uint8))
                            all_scores.append(0.0)
                    else:
                        H, W = image.shape[:2]
                        all_masks.append(np.zeros((H, W), dtype=np.uint8))
                        all_scores.append(0.0)
                except Exception as e:
                    print(f"Error in SAM prediction: {e}")
                    H, W = image.shape[:2]
                    all_masks.append(np.zeros((H, W), dtype=np.uint8))
                    all_scores.append(0.0)
        else:
            # Use original SAM
            # Convert image to RGB if needed
            if image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            self.sam_predictor.set_image(image_rgb)
            
            # Process each box
            for box in boxes:
                x1, y1, x2, y2 = box.astype(int)
                
                # Convert box to SAM format (center, width, height)
                box_sam = np.array([x1, y1, x2, y2])
                
                masks, scores, _ = self.sam_predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=box_sam[None, :],
                    multimask_output=multimask_output
                )
                
                # Take best mask
                best_idx = np.argmax(scores)
                all_masks.append(masks[best_idx].astype(np.uint8) * 255)
                all_scores.append(float(scores[best_idx]))
        
        return all_masks, all_scores
    
    def predict(
        self,
        image_path: str,
        text_prompt: str,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
        visualize: bool = True,
        save_path: Optional[str] = None
    ) -> Dict:
        """
        Complete pipeline: Text prompt -> Bounding boxes -> Segmentation masks.
        
        Args:
            image_path: Path to input image
            text_prompt: Text description (e.g., "crack", "taping area")
            box_threshold: Confidence threshold for boxes
            text_threshold: Confidence threshold for text matching
            visualize: Whether to create visualization
            save_path: Optional path to save visualization
            
        Returns:
            Dictionary with:
            - 'masks': List of binary masks
            - 'boxes': Bounding boxes
            - 'scores': Detection scores
            - 'labels': Labels
        """
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        print(f"Processing image: {image_path}")
        print(f"Text prompt: '{text_prompt}'")
        
        # Step 1: Detect bounding boxes with Grounding DINO
        print("Step 1: Detecting bounding boxes...")
        boxes, scores, labels = self.detect_boxes(
            image=image,
            text_prompt=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold
        )
        
        print(f"  Found {len(boxes)} bounding box(es)")
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            print(f"    Box {i+1}: {label} (confidence: {score:.3f})")
        
        if len(boxes) == 0:
            print("  No boxes detected! Returning empty masks.")
            H, W = image.shape[:2]
            return {
                'masks': [np.zeros((H, W), dtype=np.uint8)],
                'boxes': boxes,
                'scores': scores,
                'labels': labels
            }
        
        # Step 2: Generate segmentation masks with SAM
        print("Step 2: Generating segmentation masks...")
        masks, mask_scores = self.segment_from_boxes(
            image=image,
            boxes=boxes,
            multimask_output=False
        )
        
        print(f"  Generated {len(masks)} mask(s)")
        
        # Visualize if requested
        if visualize:
            self.visualize(
                image=image,
                boxes=boxes,
                masks=masks,
                labels=labels,
                scores=scores,
                text_prompt=text_prompt,
                save_path=save_path
            )
        
        return {
            'masks': masks,
            'boxes': boxes,
            'scores': scores,
            'labels': labels,
            'mask_scores': mask_scores
        }
    
    def visualize(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        masks: List[np.ndarray],
        labels: List[str],
        scores: List[float],
        text_prompt: str,
        save_path: Optional[str] = None
    ):
        """
        Visualize results.
        
        Args:
            image: Original image
            boxes: Bounding boxes
            masks: Segmentation masks
            labels: Labels
            scores: Detection scores
            text_prompt: Text prompt used
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Convert BGR to RGB for display
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Original image with boxes
        ax = axes[0]
        ax.imshow(image_rgb)
        ax.set_title(f"Original Image\nPrompt: '{text_prompt}'", fontsize=12)
        ax.axis('off')
        
        # Draw bounding boxes
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            x1, y1, x2, y2 = box.astype(int)
            rect = plt.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                fill=False, edgecolor='red', linewidth=2
            )
            ax.add_patch(rect)
            ax.text(x1, y1-5, f"{label}: {score:.2f}", 
                   color='red', fontsize=10, weight='bold')
        
        # Masks overlay
        ax = axes[1]
        ax.imshow(image_rgb)
        ax.set_title("Segmentation Masks", fontsize=12)
        ax.axis('off')
        
        # Overlay masks
        combined_mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        colors = plt.cm.tab10(np.linspace(0, 1, len(masks)))
        
        for i, mask in enumerate(masks):
            mask_binary = (mask > 127).astype(np.uint8)
            combined_mask = np.maximum(combined_mask, mask_binary * (i + 1))
            
            # Overlay with transparency
            color_mask = np.zeros((*mask_binary.shape, 4))
            color_mask[:, :, :3] = colors[i][:3]
            color_mask[:, :, 3] = mask_binary * 0.5
            
            ax.imshow(color_mask)
        
        # Final result
        ax = axes[2]
        ax.imshow(image_rgb)
        ax.set_title("Final Result", fontsize=12)
        ax.axis('off')
        
        # Overlay masks with better visualization
        for i, mask in enumerate(masks):
            mask_binary = (mask > 127).astype(np.uint8)
            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                ax.plot(contour[:, 0, 0], contour[:, 0, 1], 
                       color=colors[i], linewidth=2)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Visualization saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()


def main():
    """
    Example usage of Grounded SAM.
    """
    # Configuration
    image_path = "/content/cracks-1/test/images/2056_jpg.rf.fcaee5d61a6899794e43b67ca35e2f33.jpg"
    text_prompt = "crack"
    
    # Optional: Specify paths (if you have custom checkpoints)
    # grounding_dino_config = "path/to/config.py"
    # grounding_dino_checkpoint = "path/to/checkpoint.pth"
    # sam_model_path = "sam2.1_b.pt"
    
    print("="*80)
    print("Grounded SAM: Text-Guided Segmentation")
    print("="*80)
    
    # Initialize model
    try:
        model = GroundedSAM(
            sam_model_path="sam2.1_b.pt",  # Will download if needed
            # grounding_dino_config=grounding_dino_config,  # Optional
            # grounding_dino_checkpoint=grounding_dino_checkpoint,  # Optional
        )
    except Exception as e:
        print(f"Error initializing model: {e}")
        print("\nTrying with Ultralytics SAM only (no Grounding DINO)...")
        # Fallback: Use SAM with simple box generation
        model = GroundedSAM(
            sam_model_path="sam2.1_b.pt",
        )
        model.use_grounding_dino = False
    
    # Run prediction
    results = model.predict(
        image_path=image_path,
        text_prompt=text_prompt,
        box_threshold=0.3,
        text_threshold=0.25,
        visualize=True,
        save_path="grounded_sam_result.png"
    )
    
    print("\n" + "="*80)
    print("Results Summary")
    print("="*80)
    print(f"Number of masks: {len(results['masks'])}")
    print(f"Number of boxes: {len(results['boxes'])}")
    for i, (mask, box, score, label) in enumerate(zip(
        results['masks'], results['boxes'], 
        results['scores'], results['labels']
    )):
        mask_area = np.sum(mask > 127) / (mask.shape[0] * mask.shape[1]) * 100
        print(f"\nDetection {i+1}:")
        print(f"  Label: {label}")
        print(f"  Confidence: {score:.3f}")
        print(f"  Box: {box}")
        print(f"  Mask area: {mask_area:.2f}% of image")
    
    return results


if __name__ == "__main__":
    results = main()

