# coding:utf-8
"""
Loss functions for single-class semantic edge detection.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryEdgeLoss(nn.Module):
    """
    Binary Cross-Entropy loss for edge detection with class balancing.
    
    Edge pixels are typically much fewer than background pixels,
    so we use pos_weight to balance the classes.
    
    Args:
        pos_weight: Weight for positive class (edges). Higher values give more
                   importance to edge pixels. Default: 10.0
    """
    def __init__(self, pos_weight=10.0):
        super(BinaryEdgeLoss, self).__init__()
        self.pos_weight = pos_weight
        # Don't register pos_weight as a buffer, we'll create it on the fly in forward
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='mean')
    
    def forward(self, pred, target):
        """
        Compute binary cross-entropy loss.
        
        Args:
            pred: Predicted edge map (B, 1, H, W), raw logits (before sigmoid)
            target: Ground truth edge map (B, 1, H, W), binary values (0 or 1)
            
        Returns:
            loss: BCE loss value
        """
        # Ensure target is float and in [0, 1]
        target = target.float()
        
        # Create pos_weight on the same device as pred
        pos_weight = torch.tensor([self.pos_weight], dtype=pred.dtype, device=pred.device)
        
        # Compute loss with pos_weight on correct device
        loss = F.binary_cross_entropy_with_logits(pred, target, pos_weight=pos_weight)
        
        return loss


class DiceLoss(nn.Module):
    """
    Dice loss for edge detection.
    Useful for handling class imbalance.
    """
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Compute Dice loss.
        
        Args:
            pred: Predicted edge map after sigmoid (B, 1, H, W)
            target: Ground truth edge map (B, 1, H, W)
            
        Returns:
            loss: Dice loss value
        """
        pred = torch.sigmoid(pred) if pred.max() > 1 else pred
        target = target.float()
        
        # Flatten
        pred = pred.view(-1)
        target = target.view(-1)
        
        # Compute Dice coefficient
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice


class CombinedEdgeLoss(nn.Module):
    """
    Combined loss for edge detection: BCE + Dice.
    
    Args:
        bce_weight: Weight for BCE loss
        dice_weight: Weight for Dice loss
        pos_weight: Positive weight for BCE loss
    """
    def __init__(self, bce_weight=1.0, dice_weight=1.0, pos_weight=10.0):
        super(CombinedEdgeLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce_loss = BinaryEdgeLoss(pos_weight=pos_weight)
        self.dice_loss = DiceLoss()
    
    def forward(self, pred, target):
        """
        Compute combined loss.
        
        Args:
            pred: Predicted edge map (B, 1, H, W)
            target: Ground truth edge map (B, 1, H, W)
            
        Returns:
            loss: Combined loss value
        """
        bce_loss = self.bce_loss(pred, target)
        dice_loss = self.dice_loss(pred, target)
        
        total_loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss
        
        return total_loss


class OHEMBCELoss(nn.Module):
    """
    Online Hard Example Mining (OHEM) BCE loss for edge detection.
    Focuses on hard examples during training.
    
    Args:
        thresh: Threshold for selecting hard examples
        min_kept: Minimum number of pixels to keep
        pos_weight: Weight for positive class
    """
    def __init__(self, thresh=0.5, min_kept=1000, pos_weight=10.0):
        super(OHEMBCELoss, self).__init__()
        self.thresh = thresh
        self.min_kept = min_kept
        self.pos_weight = pos_weight
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')
    
    def forward(self, pred, target):
        """
        Compute OHEM BCE loss.
        
        Args:
            pred: Predicted edge map (B, 1, H, W)
            target: Ground truth edge map (B, 1, H, W)
            
        Returns:
            loss: OHEM BCE loss value
        """
        # Get prediction probabilities
        pred_sigmoid = torch.sigmoid(pred)
        target_float = target.float()
        
        # Create pos_weight on the same device as pred
        pos_weight = torch.tensor([self.pos_weight], dtype=pred.dtype, device=pred.device)
        
        # Compute per-pixel loss with proper device handling
        pixel_loss = F.binary_cross_entropy_with_logits(pred, target_float, 
                                                         pos_weight=pos_weight, 
                                                         reduction='none').squeeze(1)
        
        # Create weight map
        with torch.no_grad():
            error = torch.abs(pred_sigmoid.squeeze(1) - target_float.squeeze(1))
            threshold = self.thresh
            
            # Keep pixels with high error or positive labels
            kept_mask = (error > threshold) | (target_float.squeeze(1) > 0.5)
            kept_pixels = kept_mask.sum()
            
            # Ensure minimum number of pixels
            if kept_pixels < self.min_kept:
                # Select top-k hardest pixels
                all_errors = error.view(-1)
                k = min(self.min_kept, all_errors.numel())
                topk_errors, _ = torch.topk(all_errors, k)
                threshold = topk_errors[-1] if k > 0 else 0
                kept_mask = error >= threshold
        
        # Apply weights
        pixel_loss = pixel_loss * kept_mask.float()
        
        # Compute weighted loss
        if kept_mask.sum() > 0:
            loss = pixel_loss.sum() / kept_mask.sum()
        else:
            loss = pixel_loss.mean()
        
        return loss
