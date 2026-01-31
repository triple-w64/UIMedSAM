import os
import argparse
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import cv2
import torch.nn.functional as F

from segment_anything import sam_model_registry
from model.UIMedSAM import UIMedSAM

def parse_args():
    parser = argparse.ArgumentParser(description="Inference UIMedSAM")
    parser.add_argument("--image_path", type=str, required=True, help="Path to input image or directory")
    parser.add_argument("--mask_path", type=str, default=None, help="Path to ground truth mask or directory (used for bbox prompt)")
    parser.add_argument("--sam_checkpoint", type=str, default="./checkpoint/sam_vit_b_01ec64.pth", help="Path to SAM checkpoint")
    parser.add_argument("--uimedsam_checkpoint", type=str, required=True, help="Path to trained UIMedSAM checkpoint")
    parser.add_argument("--model_type", type=str, default="vit_b", help="SAM model type")
    parser.add_argument("--output_dir", type=str, default="./inference_results", help="Directory to save results")
    parser.add_argument("--image_size", type=int, default=1024, help="Input image size")
    parser.add_argument("--lora_rank", type=int, default=4, help="Rank of LoRA")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bbox_shift", type=int, default=0, help="Random shift for bbox (0 for deterministic inference)")
    parser.add_argument("--gui", action="store_true", help="Use GUI to draw bbox prompt when no mask is provided")
    parser.add_argument("--gui_window", type=str, default="UIMedSAM - Draw BBox", help="GUI window title")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for binary mask")
    parser.add_argument("--smooth_sigma", type=float, default=0.0, help="Gaussian blur sigma before threshold (0 to disable)")
    parser.add_argument("--soft_vis", action="store_true", help="Use soft mask (probability) for visualization")
    parser.add_argument("--save_soft", action="store_true", help="Save soft mask probability map as *_prob.png")
    parser.add_argument("--output_size", type=int, nargs=2, default=None, metavar=("H", "W"), help="Override output mask size (H W)")
    return parser.parse_args()

def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)
    
def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0,0,0,0), lw=2))

def get_bbox_from_mask(mask, bbox_shift=0):
    y_indices, x_indices = np.where(mask > 0)
    if len(y_indices) > 0:
        x_min, x_max = np.min(x_indices), np.max(x_indices)
        y_min, y_max = np.min(y_indices), np.max(y_indices)
        
        if bbox_shift > 0:
            H, W = mask.shape
            x_min = max(0, x_min - np.random.randint(0, bbox_shift))
            x_max = min(W, x_max + np.random.randint(0, bbox_shift))
            y_min = max(0, y_min - np.random.randint(0, bbox_shift))
            y_max = min(H, y_max + np.random.randint(0, bbox_shift))

        return np.array([x_min, y_min, x_max, y_max])
    else:
        return None

def get_bbox_from_gui(image_bgr, window_name="UIMedSAM - Draw BBox"):
    clone = image_bgr.copy()
    bbox = None
    drawing = False
    start_point = None

    def mouse_callback(event, x, y, flags, param):
        nonlocal drawing, start_point, bbox, clone
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            temp = clone.copy()
            cv2.rectangle(temp, start_point, (x, y), (0, 255, 0), 2)
            cv2.imshow(window_name, temp)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            end_point = (x, y)
            x0, y0 = start_point
            x1, y1 = end_point
            x_min, x_max = sorted([x0, x1])
            y_min, y_max = sorted([y0, y1])
            bbox = np.array([x_min, y_min, x_max, y_max], dtype=np.int32)
            temp = clone.copy()
            cv2.rectangle(temp, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            cv2.imshow(window_name, temp)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, clone)
    cv2.setMouseCallback(window_name, mouse_callback)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            clone = image_bgr.copy()
            bbox = None
            cv2.imshow(window_name, clone)
        elif key == ord('c'):
            break
        elif key == ord('q'):
            bbox = None
            break

    cv2.destroyWindow(window_name)
    return bbox

def inference(args):
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load Model
    print(f"Loading SAM model from {args.sam_checkpoint}...")
    sam = sam_model_registry[args.model_type](checkpoint=args.sam_checkpoint)
    model = UIMedSAM(sam, r=args.lora_rank).to(device)
    
    print(f"Loading UIMedSAM weights from {args.uimedsam_checkpoint}...")
    state_dict = torch.load(args.uimedsam_checkpoint, map_location=device)
    model.load_lora_parameters(state_dict)
    model.eval()

    # 2. Prepare Data
    if os.path.isdir(args.image_path):
        image_files = [os.path.join(args.image_path, f) for f in os.listdir(args.image_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp'))]
    else:
        image_files = [args.image_path]

    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
    ])
    
    # Mask transform for bbox generation (nearest neighbor)
    mask_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size), interpolation=transforms.InterpolationMode.NEAREST),
    ])

    for img_path in image_files:
        img_name = os.path.basename(img_path)
        print(f"Processing {img_name}...")
        
        # Load Image
        try:
            image_pil = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Could not open image {img_path}: {e}")
            continue

        original_size_wh = image_pil.size # (W, H)
        original_size_hw = (original_size_wh[1], original_size_wh[0]) # (H, W)
        
        # Preprocess for Model
        # Resize to 1024x1024 and convert to tensor [0, 1]
        input_image_tensor = transform(image_pil)
        # Scale to [0, 255] as expected by SAM preprocess
        input_image = input_image_tensor.unsqueeze(0).to(device) * 255.0
        
        # Get Bbox Prompt
        bbox = None
        if args.mask_path:
            mask_file = None
            if os.path.isdir(args.mask_path):
                # Try to find matching mask
                candidates = [img_name, os.path.splitext(img_name)[0] + ".png", os.path.splitext(img_name)[0] + ".jpg"]
                for c in candidates:
                    p = os.path.join(args.mask_path, c)
                    if os.path.exists(p):
                        mask_file = p
                        break
            else:
                mask_file = args.mask_path
            
            if mask_file and os.path.exists(mask_file):
                mask_pil = Image.open(mask_file).convert("L")
                # Resize mask to 1024x1024 to match input image for bbox calculation
                mask_resized = mask_transform(mask_pil)
                mask_np = np.array(mask_resized)
                # Binarize
                mask_np = (mask_np > 128).astype(np.uint8)
                
                bbox = get_bbox_from_mask(mask_np, bbox_shift=args.bbox_shift)
            else:
                print(f"Mask not found for {img_name}, using full image box.")
        
        if bbox is None and args.gui:
            # Draw bbox on resized image (image_size x image_size)
            resized_bgr = cv2.resize(np.array(image_pil)[:, :, ::-1], (args.image_size, args.image_size))
            print("GUI mode: drag to draw bbox, press 'c' to confirm, 'r' to reset, 'q' to skip.")
            bbox = get_bbox_from_gui(resized_bgr, window_name=args.gui_window)

        if bbox is None:
            # Fallback to full image box (0, 0, 1024, 1024)
            bbox = np.array([0, 0, args.image_size, args.image_size])

        # Convert bbox to tensor
        box_torch = torch.tensor(bbox, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device) # (B, 1, 4)

        # Inference
        with torch.no_grad():
            # Pass original_size to get output in original resolution
            preds = model(input_image, box_torch=box_torch, original_size=original_size_hw)

            # Optional: upsample to higher output resolution
            if args.output_size is not None:
                preds = F.interpolate(
                    preds,
                    size=tuple(args.output_size),
                    mode="bilinear",
                    align_corners=False,
                )
            
            # Sigmoid and Threshold
            prob = torch.sigmoid(preds)
            prob_map = prob[0, 0].cpu().numpy()

            # Optional smoothing before threshold
            if args.smooth_sigma and args.smooth_sigma > 0:
                prob_map = cv2.GaussianBlur(prob_map, (0, 0), args.smooth_sigma)

            pred_mask = (prob_map > args.threshold).astype(np.uint8)

        # Save Result
        # 1. Save binary mask
        save_name = os.path.splitext(img_name)[0] + "_pred.png"
        save_path = os.path.join(args.output_dir, save_name)
        Image.fromarray((pred_mask * 255).astype(np.uint8)).save(save_path)

        if args.save_soft:
            soft_name = os.path.splitext(img_name)[0] + "_prob.png"
            soft_path = os.path.join(args.output_dir, soft_name)
            Image.fromarray((prob_map * 255).astype(np.uint8)).save(soft_path)
        
        # 2. Save visualization (Image + Box + Mask)
        plt.figure(figsize=(10, 10))
        plt.imshow(image_pil)
        
        # Scale bbox from 1024 coordinates to original coordinates for visualization
        scale_x = original_size_wh[0] / args.image_size
        scale_y = original_size_wh[1] / args.image_size
        bbox_orig = bbox * np.array([scale_x, scale_y, scale_x, scale_y])
        
        show_box(bbox_orig, plt.gca())

        # Resize mask for visualization to match original image size
        if prob_map.shape != (original_size_hw[0], original_size_hw[1]):
            prob_vis = cv2.resize(prob_map, (original_size_wh[0], original_size_wh[1]), interpolation=cv2.INTER_LINEAR)
            mask_vis = (prob_vis > args.threshold).astype(np.uint8)
        else:
            prob_vis = prob_map
            mask_vis = pred_mask

        show_mask(prob_vis if args.soft_vis else mask_vis, plt.gca())
        plt.axis('off')
        vis_save_path = os.path.join(args.output_dir, os.path.splitext(img_name)[0] + "_vis.png")
        plt.savefig(vis_save_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        
        print(f"Saved result to {save_path}")

if __name__ == "__main__":
    args = parse_args()
    inference(args)
