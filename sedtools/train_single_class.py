# coding:utf-8
"""
Training script for single-class semantic edge detection.
Supports CASENet, DFF, and Top_Down models.
"""
import os
import sys
import torch
from torch.backends import cudnn
import numpy as np
import random
from argparse import ArgumentParser
import time
from tqdm import tqdm

# Add project directory to path
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_dir)
sys.path.append(project_dir)

from utils.edge_losses import BinaryEdgeLoss, CombinedEdgeLoss
from torch.utils.data import DataLoader
from runtime_utils import freeze_batchnorm


def before_train(args):
    """Prepare training directory"""
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    if not os.path.exists(os.path.join(args.save_dir, "visual")):
        os.makedirs(os.path.join(args.save_dir, "visual"))
    
    with open(os.path.join(args.save_dir, 'args.txt'), "w") as fp:
        fp.write(str(args))


def build_dataset(args):
    """Build dataset loaders"""
    from utils.custom_datasets import CustomEdgeTrain, CustomEdgeVal
    
    dataset_train = CustomEdgeTrain(
        args.root_dir, 
        args.flist_train, 
        crop_size=args.crop_size
    )
    dataset_val = CustomEdgeVal(
        args.root_dir, 
        args.flist_val, 
        crop_size=args.crop_size
    )
    
    return dataset_train, dataset_val


def build_optimizer_and_scheduler(args, extractor, model):
    """Build optimizer and learning rate scheduler"""
    group_params = list()
    
    # Add backbone parameters
    if 'swin' in args.backbone:
        from optim import add_swin_params
        add_swin_params(
            group_params, extractor, base_lr=args.base_lr, lr_scale=1, weight_decay=0.01
        )
    else:
        from optim import add_vit_layer_decay_params
        add_vit_layer_decay_params(
            group_params, extractor, base_lr=args.base_lr, weight_decay=0.01
        )
    
    # Add model (decoder) parameters with lr_scale
    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'bias' in name:
                group_params.append({
                    'params': param, 
                    'lr': args.base_lr * 2, 
                    'weight_decay': 0.0,
                    'lr_scale': 2.0  # Add lr_scale for decoder bias
                })
            else:
                group_params.append({
                    'params': param, 
                    'lr': args.base_lr, 
                    'weight_decay': 0.01,
                    'lr_scale': 1.0  # Add lr_scale for decoder weights
                })
    
    from torch.optim import AdamW
    optimizer = AdamW(
        params=group_params,
        lr=args.base_lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01
    )
    
    from optim import LrSchedulerWithWarmup
    scheduler = LrSchedulerWithWarmup(
        optimizer,
        max_iters=args.num_iters,
        base_lr=args.base_lr,
        warmup_steps=500,
        eta_min=1e-6,
        anneal_strategy='cos'
    )
    
    return optimizer, scheduler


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
    if args.backbone == "resnet101":
        res1, res2, res3, res4, res5 = extractor(images)
    else:
        res1 = None
        res2, res3, res4, res5 = extractor(images)
    
    pred_edge = model(images, res1, res2, res3, res4, res5)
    return pred_edge


def train_epoch(args, extractor, model, dataloader, optimizer, scheduler, criterion, cur_iter):
    """Train for one epoch"""
    extractor.eval()
    model.train()
    
    pbar = tqdm(dataloader, total=len(dataloader))
    for images, labels, segs, edges, info in pbar:
        images = images.to(args.device)
        edges = edges.to(args.device)
        
        # Forward pass
        pred_edge = run_forward(args, images, extractor, model)
        
        # Compute loss
        loss = criterion(pred_edge, edges)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update learning rate
        scheduler.step(cur_iter)
        
        # Logging
        pbar.set_description(f"Iter {cur_iter}, Loss: {loss.item():.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        cur_iter += 1
        if cur_iter > args.num_iters:
            break
    
    return cur_iter


def validate(args, extractor, model, dataloader, criterion):
    """Validate the model"""
    extractor.eval()
    model.eval()
    
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for images, labels, segs, edges, info in tqdm(dataloader, total=len(dataloader)):
            images = images.to(args.device)
            edges = edges.to(args.device)
            
            pred_edge = run_forward(args, images, extractor, model)
            loss = criterion(pred_edge, edges)
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss


def save_checkpoint(args, extractor, model, optimizer, cur_iter, filename):
    """Save model checkpoint"""
    to_save = {
        'cur_iter': cur_iter,
        'extractor': extractor.state_dict(),
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict()
    }
    torch.save(to_save, filename)
    print(f"Saved checkpoint: {filename}")


def train(args):
    """Main training loop"""
    # Build components
    from sedtools.components.buildExtractor import build_extractor
    extractor, feat_chans = build_extractor(args)
    model = build_model(args, feat_chans)
    
    dataset_train, dataset_val = build_dataset(args)
    loader_train = DataLoader(dataset_train, num_workers=args.num_workers,
                              batch_size=args.batch_size, shuffle=True, drop_last=True)
    loader_val = DataLoader(dataset_val, num_workers=args.num_workers,
                            batch_size=args.batch_size, shuffle=False, drop_last=False)
    
    # Build loss function - BCE with class balancing for edge detection
    if args.use_combined_loss:
        criterion = CombinedEdgeLoss(bce_weight=1.0, dice_weight=1.0, pos_weight=args.pos_weight)
    else:
        criterion = BinaryEdgeLoss(pos_weight=args.pos_weight)
    
    # Build optimizer
    optimizer, scheduler = build_optimizer_and_scheduler(args, extractor, model)
    
    # Load pre-trained backbone if specified
    if args.pre_model:
        if os.path.exists(args.pre_model):
            checkpoint = torch.load(args.pre_model)
            if 'state_dict' in checkpoint:
                extractor.load_state_dict(checkpoint['state_dict'], strict=False)
            elif 'extractor' in checkpoint:
                extractor.load_state_dict(checkpoint['extractor'], strict=False)
            else:
                extractor.load_state_dict(checkpoint, strict=False)
            print(f"Loaded pre-trained backbone from {args.pre_model}")
    
    # Freeze backbone
    freeze_batchnorm(extractor)
    for param in extractor.parameters():
        param.requires_grad = False
    
    # Training loop
    extractor.eval()
    model.train()
    cur_iter = 0
    best_val_loss = float('inf')
    
    while cur_iter <= args.num_iters:
        cur_iter = train_epoch(args, extractor, model, loader_train, 
                              optimizer, scheduler, criterion, cur_iter)
        
        # Validation
        if cur_iter % args.iters_val == 0:
            val_loss = validate(args, extractor, model, loader_val, criterion)
            print(f"Validation at iter {cur_iter}: Loss = {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(args, extractor, model, optimizer, cur_iter,
                               os.path.join(args.save_dir, 'model_best.pth'))
        
        # Save periodic checkpoints
        if cur_iter % args.iters_save == 0:
            save_checkpoint(args, extractor, model, optimizer, cur_iter,
                           os.path.join(args.save_dir, f'model_iter_{cur_iter}.pth'))
    
    # Save final model
    save_checkpoint(args, extractor, model, optimizer, cur_iter,
                   os.path.join(args.save_dir, 'model_final.pth'))


def main():
    parser = ArgumentParser(description="Train single-class edge detection model")
    
    # Dataset parameters
    parser.add_argument('--root_dir', type=str, default=r'D:\chens\Data\data_ldi',
                       help='Root directory of dataset')
    parser.add_argument('--flist_train', type=str, default='image_train.lst',
                       help='Training file list')
    parser.add_argument('--flist_val', type=str, default='image_test.lst',
                       help='Validation file list')
    
    # Model parameters
    parser.add_argument('--model_name', type=str, default='top_down',
                       choices=['casenet', 'dff', 'top_down'],
                       help='Model architecture')
    parser.add_argument('--backbone', type=str, default='resnet101',
                       help='Backbone network')
    
    # Training parameters
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--num_iters', type=int, default=50000)
    parser.add_argument('--base_lr', type=float, default=1e-4)
    parser.add_argument('--crop_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--pos_weight', type=float, default=10.0,
                       help='Positive weight for BCE loss (edges are rare)')
    
    # Logging and saving
    parser.add_argument('--iters_val', type=int, default=2000,
                       help='Validation interval')
    parser.add_argument('--iters_save', type=int, default=5000,
                       help='Checkpoint saving interval')
    parser.add_argument('--save_dir', type=str, default=r'D:\chens\project\SED1\checkpoints')
    parser.add_argument('--pre_model', type=str, default=None,
                       help='Pre-trained backbone checkpoint')
    parser.add_argument('--use_combined_loss', action='store_true',
                       help='Use combined BCE+Dice loss instead of plain BCE')
    
    args = parser.parse_args()
    
    # Set random seeds
    SEED = 42
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    cudnn.enabled = True
    cudnn.benchmark = True
    
    # Prepare training
    before_train(args)
    
    # Start training
    print("========== START TRAINING ==========")
    train(args)
    print("========== TRAINING FINISHED ==========")


if __name__ == '__main__':
    main()

