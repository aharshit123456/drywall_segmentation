"""
Simple example: Grounded SAM for text-guided segmentation.

This script implements the exact task:
- Use Grounding DINO to detect "crack" in the image
- Use SAM to segment the detected regions
"""

import torch
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

# Try different import methods
try:
    from ultralytics import SAM
    USE_ULTRA_SAM = True
    print("✓ Using Ultralytics SAM")
except ImportError:
    USE_ULTRA_SAM = False
    print("Ultralytics SAM not available")

try:
    from groundingdino.util.inference import load_model, load_image, predict
    from groundingdino.util import box_ops
    USE_GROUNDING_DINO = True
    print("✓ Using Grounding DINO")
except ImportError:
    USE_GROUNDING_DINO = False
    print("Grounding DINO not available, using OWL-ViT fallback")

# Fallback: OWL-ViT
if not USE_GROUNDING_DINO:
    try:
        from transformers import pipeline
        USE_OWL_VIT = True
        print("✓ Using OWL-ViT as fallback")
    except ImportError:
        USE_OWL_VIT = False
        print("OWL-ViT not available")


def detect_with_grounding_dino(image_path: str, text_prompt: str):
    """
    Detect objects using Grounding DINO.
    
    Returns:
        boxes: (N, 4) array in pixel coordinates [x1, y1, x2, y2]
        scores: List of confidence scores
    """
    if not USE_GROUNDING_DINO:
        raise ImportError("Grounding DINO not available")
    
    # Load model (you may need to adjust paths)
    config_file = "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    checkpoint_file = "groundingdino_swint_ogc.pth"
    
    model = load_model(config_file, checkpoint_file)
    
    # Load image
    image_source, image = load_image(image_path)
    
    # Predict
    boxes, logits, phrases = predict(
        model=model,
        image=image,
        caption=text_prompt,
        box_threshold=0.3,
        text_threshold=0.25
    )
    
    # Convert to pixel coordinates
    H, W, _ = image_source.shape
    boxes_denorm = box_ops.box_cxcywh_to_xyxy(boxes) * torch.tensor([W, H, W, H])
    boxes_pixel = boxes_denorm.numpy()
    
    return boxes_pixel, logits.tolist()


def detect_with_owl_vit(image_path: str, text_prompt: str):
    """
    Detect objects using OWL-ViT (fallback if Grounding DINO not available).
    
    Returns:
        boxes: (N, 4) array in pixel coordinates [x1, y1, x2, y2]
        scores: List of confidence scores
    """
    if not USE_OWL_VIT:
        raise ImportError("OWL-ViT not available")
    
    # Load detector
    detector = pipeline(model="google/owlvit-base-patch32", task="zero-shot-object-detection")
    
    # Load image
    image = Image.open(image_path)
    
    # Detect
    outputs = detector(image, candidate_labels=[text_prompt])
    
    # Extract boxes
    boxes = []
    scores = []
    for output in outputs:
        box = output['box']
        boxes.append([box['xmin'], box['ymin'], box['xmax'], box['ymax']])
        scores.append(output['score'])
    
    return np.array(boxes), scores


def segment_with_sam(image_path: str, boxes: np.ndarray):
    """
    Segment objects using SAM with bounding boxes as prompts.
    
    Args:
        image_path: Path to image
        boxes: Bounding boxes (N, 4) in format [x1, y1, x2, y2]
        
    Returns:
        masks: List of binary masks
    """
    if not USE_ULTRA_SAM:
        raise ImportError("Ultralytics SAM not available")
    
    # Load SAM model
    model = SAM("sam2.1_b.pt")  # Will download if needed
    
    # Load image
    image = Image.open(image_path)
    
    # Convert boxes to format expected by Ultralytics SAM
    # Format: [[x1, y1, x2, y2], ...]
    bboxes = boxes.tolist()
    
    # Run SAM
    results = model.predict(
        source=image,
        bboxes=bboxes,
        verbose=False
    )
    
    # Extract masks
    masks = []
    if results and len(results) > 0:
        result = results[0]
        if hasattr(result, 'masks') and result.masks is not None:
            mask_data = result.masks.data.cpu().numpy()  # (N, H, W)
            for mask in mask_data:
                masks.append(mask.astype(np.uint8) * 255)
    
    return masks


def visualize_results(image_path: str, boxes: np.ndarray, masks: list, text_prompt: str, save_path: str = None):
    """
    Visualize detection and segmentation results.
    """
    # Load image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original with boxes
    ax = axes[0]
    ax.imshow(image_rgb)
    ax.set_title(f"Detection: '{text_prompt}'", fontsize=14, weight='bold')
    ax.axis('off')
    
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.astype(int)
        rect = plt.Rectangle(
            (x1, y1), x2-x1, y2-y1,
            fill=False, edgecolor='red', linewidth=3
        )
        ax.add_patch(rect)
        ax.text(x1, y1-10, f"Box {i+1}", 
               color='red', fontsize=12, weight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Masks overlay
    ax = axes[1]
    ax.imshow(image_rgb)
    ax.set_title("Segmentation Masks", fontsize=14, weight='bold')
    ax.axis('off')
    
    # Overlay masks with transparency
    for i, mask in enumerate(masks):
        mask_binary = (mask > 127).astype(np.float32)
        color = plt.cm.tab10(i)[:3]
        overlay = np.zeros((*mask_binary.shape, 4))
        overlay[:, :, :3] = color
        overlay[:, :, 3] = mask_binary * 0.6
        ax.imshow(overlay)
    
    # Final result with contours
    ax = axes[2]
    ax.imshow(image_rgb)
    ax.set_title("Final Result", fontsize=14, weight='bold')
    ax.axis('off')
    
    # Draw contours
    for i, mask in enumerate(masks):
        mask_binary = (mask > 127).astype(np.uint8)
        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = plt.cm.tab10(i)[:3]
        for contour in contours:
            ax.plot(contour[:, 0, 0], contour[:, 0, 1], 
                   color=color, linewidth=3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Visualization saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    """
    Main function: Implement Grounded SAM for the specific task.
    """
    # Task parameters
    image_path = "/content/cracks-1/test/images/2056_jpg.rf.fcaee5d61a6899794e43b67ca35e2f33.jpg"
    text_prompt = "crack"
    
    print("="*80)
    print("Grounded SAM: Text-Guided Segmentation")
    print("="*80)
    print(f"Image: {image_path}")
    print(f"Text Prompt: '{text_prompt}'")
    print()
    
    # Check if image exists
    if not Path(image_path).exists():
        print(f"ERROR: Image not found at {image_path}")
        print("Please update the image_path variable with the correct path.")
        return
    
    # Step 1: Detect bounding boxes
    print("Step 1: Detecting bounding boxes...")
    try:
        if USE_GROUNDING_DINO:
            boxes, scores = detect_with_grounding_dino(image_path, text_prompt)
            print(f"  ✓ Grounding DINO found {len(boxes)} box(es)")
        elif USE_OWL_VIT:
            boxes, scores = detect_with_owl_vit(image_path, text_prompt)
            print(f"  ✓ OWL-ViT found {len(boxes)} box(es)")
        else:
            print("  ✗ No detection model available!")
            print("  Please install either:")
            print("    - Grounding DINO: pip install groundingdino-py")
            print("    - OWL-ViT: pip install transformers")
            return
    except Exception as e:
        print(f"  ✗ Error in detection: {e}")
        return
    
    if len(boxes) == 0:
        print("  ⚠ No objects detected! Try adjusting thresholds or using a different prompt.")
        return
    
    for i, (box, score) in enumerate(zip(boxes, scores)):
        print(f"    Box {i+1}: {box.astype(int)} (confidence: {score:.3f})")
    
    # Step 2: Segment with SAM
    print("\nStep 2: Segmenting with SAM...")
    try:
        masks = segment_with_sam(image_path, boxes)
        print(f"  ✓ SAM generated {len(masks)} mask(s)")
    except Exception as e:
        print(f"  ✗ Error in segmentation: {e}")
        print("  Please install Ultralytics: pip install ultralytics")
        return
    
    # Step 3: Visualize
    print("\nStep 3: Visualizing results...")
    visualize_results(
        image_path=image_path,
        boxes=boxes,
        masks=masks,
        text_prompt=text_prompt,
        save_path="grounded_sam_result.png"
    )
    
    # Summary
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    print(f"Detected {len(boxes)} object(s) matching '{text_prompt}'")
    print(f"Generated {len(masks)} segmentation mask(s)")
    
    # Calculate mask statistics
    image = cv2.imread(image_path)
    H, W = image.shape[:2]
    total_pixels = H * W
    
    for i, mask in enumerate(masks):
        mask_area = np.sum(mask > 127)
        percentage = (mask_area / total_pixels) * 100
        print(f"\nMask {i+1}:")
        print(f"  Area: {mask_area:,} pixels ({percentage:.2f}% of image)")
        print(f"  Box: {boxes[i].astype(int)}")
        print(f"  Confidence: {scores[i]:.3f}")
    
    print("\n✓ Task completed successfully!")
    return {
        'boxes': boxes,
        'masks': masks,
        'scores': scores
    }


if __name__ == "__main__":
    results = main()

