###########################################################################
# Modified DFF for single-class semantic edge detection
# Original: Dynamic Feature Fusion for Semantic Edge Detection
###########################################################################
from __future__ import division
import torch
import torch.nn as nn

__all__ = ['DFFSingleClass', 'build_dff_single']


class DFFSingleClass(nn.Module):
    """
    DFF modified for single-class edge detection.
    
    Parameters
    ----------
    nclass : int
        Number of categories (should be 1 for binary edge detection)
    feat_chans : list
        Feature channels from backbone [c2, c3, c4, c5]
    norm_layer : object
        Normalization layer
    """

    def __init__(self, nclass=1, feat_chans=None, norm_layer=nn.BatchNorm2d):
        super(DFFSingleClass, self).__init__()
        self.nclass = nclass
        self.feat_chans = feat_chans
        
        # Location adaptive learner - simplified for single class
        self.ada_learner = LocationAdaptiveLearner(1, 4, 4, norm_layer=norm_layer)

        # Side outputs - all output 1 channel for binary edge detection
        self.side1 = nn.Sequential(
            nn.Conv2d(feat_chans[0], 1, 1),
            norm_layer(1)
        )
        self.side2 = nn.Sequential(
            nn.Conv2d(feat_chans[0], 1, 1, bias=True),
            norm_layer(1),
            nn.ConvTranspose2d(1, 1, 4, stride=2, padding=1, bias=False)
        )
        self.side3 = nn.Sequential(
            nn.Conv2d(feat_chans[1], 1, 1, bias=True),
            norm_layer(1),
            nn.ConvTranspose2d(1, 1, 8, stride=4, padding=2, bias=False)
        )
        self.side5 = nn.Sequential(
            nn.Conv2d(feat_chans[3], 1, 1, bias=True),
            norm_layer(1),
            nn.ConvTranspose2d(1, 1, 16, stride=8, padding=4, bias=False)
        )

        # Weight prediction for fusion
        self.side5_w = nn.Sequential(
            nn.Conv2d(feat_chans[3], 4, 1, bias=True),
            norm_layer(4),
            nn.ConvTranspose2d(4, 4, 16, stride=8, padding=4, bias=False)
        )
        
        # Sigmoid activation for probability output
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_, res1, res2, res3, res4, res5):
        """
        Forward pass.
        
        Args:
            input_: Input image tensor (B, 3, H, W)
            res1-res5: Feature maps from backbone
            
        Returns:
            pred_edge: Edge prediction after sigmoid (B, 1, H, W)
        """
        if res1 is None:
            res1 = torch.nn.functional.interpolate(res2, scale_factor=2, mode='bilinear', align_corners=False)
            res5 = torch.nn.functional.interpolate(res5, scale_factor=2, mode='bilinear', align_corners=False)

        # Get side predictions
        side1 = self.side1(res1)  # (N, 1, H, W)
        side2 = self.side2(res2)  # (N, 1, H, W)
        side3 = self.side3(res3)  # (N, 1, H, W)
        side5 = self.side5(res5)  # (N, 1, H, W)
        side5_w = self.side5_w(res5)  # (N, 4, H, W)

        # Get adaptive weights
        ada_weights = self.ada_learner(side5_w)  # (N, 1, 4, H, W)

        # Concatenate all side outputs
        fuse = torch.cat((side5, side1, side2, side3), 1)  # (N, 4, H, W)
        
        # Reshape for weighted fusion
        fuse = fuse.view(fuse.size(0), self.nclass, -1, fuse.size(2), fuse.size(3))  # (N, 1, 4, H, W)
        
        # Apply adaptive weights
        fuse = torch.mul(fuse, ada_weights)  # (N, 1, 4, H, W)
        fuse = torch.sum(fuse, 2)  # (N, 1, H, W)
        
        # Apply sigmoid for probability output
        pred_edge = self.sigmoid(fuse)

        return pred_edge


class LocationAdaptiveLearner(nn.Module):
    """Location adaptive weight learner"""

    def __init__(self, nclass, in_channels, out_channels, norm_layer=nn.BatchNorm2d):
        super(LocationAdaptiveLearner, self).__init__()
        self.nclass = nclass

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=True),
            norm_layer(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=True),
            norm_layer(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=True),
            norm_layer(out_channels)
        )

    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input feature map (N, in_channels, H, W)
            
        Returns:
            weights: Adaptive weights (N, nclass, 4, H, W)
        """
        x = self.conv1(x)  # (N, out_channels, H, W)
        x = self.conv2(x)  # (N, out_channels, H, W)
        x = self.conv3(x)  # (N, out_channels, H, W)
        x = x.view(x.size(0), self.nclass, -1, x.size(2), x.size(3))  # (N, nclass, 4, H, W)
        return x


def build_dff_single(nclasses=1, feat_chans=None):
    """
    Build DFF for single-class edge detection.
    
    Args:
        nclasses: Number of classes (should be 1)
        feat_chans: Feature channels from backbone
        
    Returns:
        model: DFFSingleClass model
    """
    # 如果未提供特征通道数，使用默认值 (对应 ConvNeXt-Tiny: [96, 192, 384, 768])
    if feat_chans is None:
        print("Warning: feat_chans is None. Using default channels for ConvNeXt-Tiny: [96, 192, 384, 768]")
        feat_chans = [96, 192, 384, 768]
    
    return DFFSingleClass(nclass=nclasses, feat_chans=feat_chans)
