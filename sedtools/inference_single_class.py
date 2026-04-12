# coding:utf-8
"""
Inference script for single-class semantic edge detection.
Supports CASENet, DFF, and Top_Down models.
Outputs probability maps (0-1) multiplied by 255 to get 0-255 values.
"""
import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import tqdm

# Add project directory to path
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_dir)
sys.path.append(project_dir)


def build_model(args, feat_chans):
    """Build edge detection model"""
    if args.model_name == "casenet":
        from models.casenet_single import build_casenet_single_class
        model = build_casenet_single_class(nclasses=1, feat_chans=feat_chans)
    elif args.model_name == "dff":
        from models.dff_single import build_dff_single
        model = build_dff_single(nclasses=1, feat_chans=feat_chans)
    elif args.model_name == "top_down":
        from models.topdown_single import build_topdown_single
        model = build_topdown_single(nclasses=1, feat_chans=feat_chans, inter_channel=256)
    else:
        raise ValueError(f"Unknown model: {args.model_name}")
    
    model = torch.nn.DataParallel(model).to(args.device)
    return model


def run_forward(args, images, extractor, model):
    """Run forward pass"""
    if args.fp16:
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            if args.backbone == "resnet101":
                res1, res2, res3, res4, res5 = extractor(images)
            else:
                res1 = None
                res2, res3, res4, res5 = extractor(images)
            
            pred_edge = model(images, res1, res2, res3, res4, res5)
    else:
        if args.backbone == "resnet101":
            res1, res2, res3, res4, res5 = extractor(images)
        else:
            res1 = None
            res2, res3, res4, res5 = extractor(images)
        
        pred_edge = model(images, res1, res2, res3, res4, res5)
    return pred_edge


def load_image(img_path, mean_value=(104.008, 116.669, 122.675)):
    """Load and preprocess image"""
    image = cv2.imread(img_path).astype(np.float32)
    if image is None:
        raise ValueError(f"Cannot read image: {img_path}")
    
    # Subtract mean (BGR format)
    image -= np.array(mean_value)
    
    # Convert to tensor (C, H, W)
    image = image.transpose((2, 0, 1))
    image = torch.from_numpy(image).unsqueeze(0)  # (1, 3, H, W)
    
    return image


def save_edge_prediction(pred_edge, img_info, output_path, scale_factor=255.0):
    """
    Save edge prediction.
    
    Args:
        pred_edge: Edge prediction tensor (1, 1, H, W) with values in [0, 1]
        img_info: Image info dict with 'orig_size'
        output_path: Output file path
        scale_factor: Factor to multiply (default 255 to get 0-255 range)
    """
    # Get original size
    orig_h, orig_w = img_info['orig_size']
    
    # Convert to numpy and resize to original size
    pred = pred_edge[0, 0].cpu().numpy()  # (H, W)
    pred = cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    
    # Scale to 0-255 range
    pred_scaled = pred * scale_factor
    pred_scaled = np.clip(pred_scaled, 0, 255)
    
    # Convert to uint8
    pred_uint8 = pred_scaled.astype(np.uint8)
    
    # Save as grayscale image
    cv2.imwrite(output_path, pred_uint8)
    print(f"Saved edge prediction to: {output_path}")


def predict_image_tile(args, extractor, model, img_path, output_path, tile_size=512, overlap=64):
    """
    Predict edge for a single image using tiled inference to save memory.
    
    Args:
        tile_size: Size of each tile (should match training crop_size)
        overlap: Overlap between tiles for seamless blending
    """
    # Load image
    image = load_image(img_path, mean_value=args.mean_value)
    
    # Get original size
    _, _, h, w = image.shape
    img_info = {'orig_size': (h, w)}
    
    # If image is smaller than tile_size, use direct inference
    if h <= tile_size and w <= tile_size:
        image = image.to(args.device)
        
        with torch.no_grad():
            pred_edge = run_forward(args, image, extractor, model)
            if not args.no_sigmoid:
                pred_edge = torch.sigmoid(pred_edge)
        
        save_edge_prediction(pred_edge, img_info, output_path, scale_factor=255.0)
        del image, pred_edge
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return
    
    # Tiled inference for large images
    print(f"Using tiled inference: tile_size={tile_size}, overlap={overlap}")
    
    # Move image to device
    image = image.to(args.device)
    
    # Create output buffer
    output_map = np.zeros((h, w), dtype=np.float32)
    weight_map = np.zeros((h, w), dtype=np.float32)
    
    # Create weighting function for smooth blending (linear ramp at edges)
    def create_weight(tile_h, tile_w, overlap):
        weight = np.ones((tile_h, tile_w), dtype=np.float32)
        # Horizontal blend
        if overlap > 0:
            ramp = np.linspace(0, 1, overlap)
            weight[:, :overlap] *= ramp[np.newaxis, :]
            weight[:, -overlap:] *= ramp[::-1][np.newaxis, :]
            # Vertical blend
            weight[:overlap, :] *= ramp[:, np.newaxis]
            weight[-overlap:, :] *= ramp[::-1][:, np.newaxis]
        return weight
    
    # Calculate tile positions
    stride = tile_size - overlap
    
    with torch.no_grad():
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                # Calculate tile boundaries
                y1, y2 = y, min(y + tile_size, h)
                x1, x2 = x, min(x + tile_size, w)
                
                # Adjust start position if tile would go out of bounds
                if y2 - y1 < tile_size:
                    y1 = max(0, y2 - tile_size)
                if x2 - x1 < tile_size:
                    x1 = max(0, x2 - tile_size)
                
                # Extract tile
                tile = image[:, :, y1:y2, x1:x2]
                tile_h, tile_w = tile.shape[2], tile.shape[3]
                
                # Run inference on tile
                if args.fp16:
                    with torch.autocast(device_type='cuda', dtype=torch.float16):
                        pred = run_forward(args, tile, extractor, model)
                        if not args.no_sigmoid:
                            pred = torch.sigmoid(pred)
                else:
                    pred = run_forward(args, tile, extractor, model)
                    if not args.no_sigmoid:
                        pred = torch.sigmoid(pred)
                
                # Convert to numpy and get weight map
                pred_np = pred[0, 0].cpu().numpy()
                weight = create_weight(tile_h, tile_w, overlap)
                
                # Accumulate prediction and weights
                output_map[y1:y2, x1:x2] += pred_np * weight
                weight_map[y1:y2, x1:x2] += weight
                
                # Clear memory
                del tile, pred, pred_np
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # Print progress
            progress = min(y + stride, h) / h * 100
            print(f"Tiled inference progress: {progress:.1f}%")
    
    # Normalize by accumulated weights
    output_map = output_map / (weight_map + 1e-8)
    
    # Resize to original size (in case of padding)
    output_map = cv2.resize(output_map, (w, h), interpolation=cv2.INTER_LINEAR)
    
    # Scale to 0-255 range
    output_map = np.clip(output_map * 255.0, 0, 255).astype(np.uint8)
    
    # Save result
    cv2.imwrite(output_path, output_map)
    print(f"Saved edge prediction to: {output_path}")
    
    # Clean up
    del image, output_map, weight_map
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def predict_dataset(args, extractor, model, flist_path, output_dir):
    """Predict edges for all images in file list"""
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Read file list
    with open(flist_path, 'r') as f:
        content = f.read().strip()
        
    # Parse file list (same format as training)
    imlist = []
    if content.startswith('['):
        import json
        try:
            data = json.loads(content.replace('\t', '').replace('\n', ','))
            for item in data:
                if len(item) >= 1:
                    impath = item[0].strip('../')
                    imlist.append(impath)
        except:
            pass
    
    if len(imlist) == 0:
        with open(flist_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) >= 1:
                    imlist.append(parts[0].strip('../'))
    
    # Process each image
    for img_path_rel in tqdm.tqdm(imlist, desc="Processing images"):
        # Construct full path
        if not os.path.isabs(img_path_rel):
            img_path = os.path.join(args.root_dir, img_path_rel)
        else:
            img_path = img_path_rel
        
        if not os.path.exists(img_path):
            print(f"Warning: Image not found: {img_path}")
            continue
        
        # Generate output path
        img_name = os.path.basename(img_path_rel)
        name_without_ext = os.path.splitext(img_name)[0]
        output_path = os.path.join(output_dir, f"{name_without_ext}_edge.png")
        
        # Predict
        try:
            predict_image_tile(args, extractor, model, img_path, output_path,
                              tile_size=args.tile_size, overlap=args.tile_overlap)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")


def predict_folder(args, extractor, model, input_folder, output_dir):
    """Predict edges for all images in a folder"""
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Supported image extensions
    supported_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
    
    # Get all image files in the folder
    image_files = []
    for filename in os.listdir(input_folder):
        ext = os.path.splitext(filename)[1].lower()
        if ext in supported_extensions:
            image_files.append(filename)
    
    if len(image_files) == 0:
        print(f"No image files found in folder: {input_folder}")
        return
    
    print(f"Found {len(image_files)} images in folder: {input_folder}")
    
    # Process each image
    for img_name in tqdm.tqdm(image_files, desc="Processing images"):
        # Construct full path
        img_path = os.path.join(input_folder, img_name)
        
        # Generate output path
        name_without_ext = os.path.splitext(img_name)[0]
        output_path = os.path.join(output_dir, f"{name_without_ext}_edge.png")
        
        # Predict
        try:
            predict_image_tile(args, extractor, model, img_path, output_path,
                              tile_size=args.tile_size, overlap=args.tile_overlap)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Inference for single-class edge detection")

    # Model parameters
    parser.add_argument('--model_name', type=str, default='top_down',
                        choices=['casenet', 'dff', 'top_down'],
                        help='Model architecture')
    parser.add_argument('--backbone', type=str, default='resnet101',
                        help='Backbone network')
    parser.add_argument('--device', type=str, default='cuda:0')

    # Input/output
    parser.add_argument('--root_dir', type=str, default='/path/to/dataset',
                        help='Root directory of dataset')
    parser.add_argument('--image', type=str, default=None,
                        help='Single image path for inference')
    parser.add_argument('--flist', type=str, default=None,
                        help='File list for batch inference')
    parser.add_argument('--folder', type=str, default=r"D:\chens\Data\final_test\imgs",
                        help='Folder containing images for batch inference')
    parser.add_argument('--output', type=str, default=r"D:\chens\Data\final_test\top_down",
                        help='Output path (file for single image, dir for batch)')

    # Checkpoint
    parser.add_argument('--checkpoint', type=str, default=r"D:\chens\project\SED1\checkpoints\model_iter_45000.pth",
                        help='Model checkpoint path')
    
    # Preprocessing
    parser.add_argument('--mean_value', type=tuple, default=(104.008, 116.669, 122.675),
                       help='Mean values for preprocessing (BGR)')
    parser.add_argument('--no_sigmoid', action='store_true',
                       help='Skip sigmoid activation (if already applied in model)')
    parser.add_argument('--fp16', action='store_true',
                       help='Use mixed precision (FP16) for inference to save memory')
    parser.add_argument('--tile_size', type=int, default=512,
                       help='Tile size for tiled inference (should match training crop_size)')
    parser.add_argument('--tile_overlap', type=int, default=64,
                       help='Overlap between tiles for seamless blending')
    parser.add_argument('--use_tiled', action='store_true',
                       help='Always use tiled inference even for small images')
    
    args = parser.parse_args()
    
    # Validate inputs
    if args.image is None and args.flist is None and args.folder is None:
        raise ValueError("Either --image, --flist, or --folder must be provided")
    if sum([args.image is not None, args.flist is not None, args.folder is not None]) > 1:
        raise ValueError("Cannot provide more than one of --image, --flist, and --folder")
    if args.output is None:
        raise ValueError("--output must be provided")
    
    # Build model
    from sedtools.components.buildExtractor import build_extractor
    extractor, feat_chans = build_extractor(args)
    model = build_model(args, feat_chans)
    
    # Load checkpoint
    print(f"Loading checkpoint from: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)
    
    # Set to eval mode
    extractor.eval()
    model.eval()
    
    # Run inference
    if args.image:
        predict_image_tile(args, extractor, model, args.image, args.output, 
                          tile_size=args.tile_size, overlap=args.tile_overlap)
    elif args.flist:
        predict_dataset(args, extractor, model, args.flist, args.output)
    elif args.folder:
        predict_folder(args, extractor, model, args.folder, args.output)
    
    print("Inference completed!")


if __name__ == '__main__':
    main()
