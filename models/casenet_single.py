# coding:utf-8
"""
Modified CASENet for single-class semantic edge detection.
Outputs binary edge map with sigmoid activation.
"""
import torch
import torch.nn as nn
import math
from .modules import SideOutputCrop, Res5OutputCrop, get_upsample_filter

BatchNorm = nn.BatchNorm2d


class CASENetSingleClass(nn.Module):
    """
    CASENet modified for single-class edge detection.
    
    Args:
        nclasses: Number of classes (default=1 for binary edge detection)
        feat_chans: Feature channels from backbone [c2, c3, c4, c5]
    """
    def __init__(self, nclasses=1, feat_chans=None):
        super(CASENetSingleClass, self).__init__()
        self.nclasses = nclasses
        self.feat_chans = feat_chans
        
        SideOutput_fn = SideOutputCrop
        Res5Output_fn = Res5OutputCrop
        
        # For single class, we use simpler configuration
        self.score_edge_side1 = SideOutput_fn(feat_chans[0])
        self.score_edge_side2 = SideOutput_fn(feat_chans[0], kernel_sz=4, stride=2)
        self.score_edge_side3 = SideOutput_fn(feat_chans[1], kernel_sz=8, stride=4)
        
        # Modified for single class - output 1 channel instead of nclasses
        self.score_edge_side5 = nn.Sequential(
            nn.Conv2d(feat_chans[3], 1, kernel_size=1, stride=1, padding=0, bias=True),
        )
        
        # Fusion layer - now for 4 inputs (side1, side2, side3, side5)
        self.edge_fusion = nn.Conv2d(4, 1, kernel_size=1, stride=1, padding=0, bias=True)
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, BatchNorm):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            if isinstance(m, nn.ConvTranspose2d):
                c1, c2, h, w = m.weight.data.size()
                weight = get_upsample_filter(h)
                m.weight.data = weight.view(1, 1, h, w).repeat(c1, c2, 1, 1)
                if m.bias is not None:
                    m.bias.data.zero_()
        
        # Manually initialize the new layers
        self.score_edge_side1.conv.weight.data.normal_(0, 0.01)
        self.score_edge_side1.conv.bias.data.zero_()
        self.score_edge_side2.conv.weight.data.normal_(0, 0.01)
        self.score_edge_side2.conv.bias.data.zero_()
        self.score_edge_side3.conv.weight.data.normal_(0, 0.01)
        self.score_edge_side3.conv.bias.data.zero_()
        self.edge_fusion.weight.data.normal_(0, 0.01)
        self.edge_fusion.bias.data.zero_()
        
        # Sigmoid activation for binary output
        self.sigmoid = nn.Sigmoid()

    def forward(self, input, res1, res2, res3, res4, res5):
        """
        Forward pass.
        
        Args:
            input: Input image tensor (B, 3, H, W)
            res1-res5: Feature maps from backbone
            
        Returns:
            pred_edge: Edge prediction after sigmoid (B, 1, H, W)
        """
        if res1 is None:
            res1 = torch.nn.functional.interpolate(res2, scale_factor=2, mode='bilinear', align_corners=False)
        
        # Get edge predictions from different scales
        side_1 = self.score_edge_side1(res1, input)  # (B, 1, H, W)
        side_2 = self.score_edge_side2(res2, input)  # (B, 1, H, W)
        side_3 = self.score_edge_side3(res3, input)  # (B, 1, H, W)
        side_5 = self.score_edge_side5(res5)  # (B, 1, H/8, W/8)
        
        # Upsample side5 to match other sides
        side_5 = torch.nn.functional.interpolate(side_5, size=side_1.shape[2:], 
                                                  mode='bilinear', align_corners=False)
        
        # Concatenate all side outputs
        fused = torch.cat([side_1, side_2, side_3, side_5], dim=1)  # (B, 4, H, W)
        
        # Fuse and apply sigmoid
        pred_edge = self.edge_fusion(fused)  # (B, 1, H, W)
        pred_edge = self.sigmoid(pred_edge)  # Apply sigmoid for probability output
        
        return pred_edge


def build_casenet_single_class(nclasses=1, feat_chans=None):
    """
    Build CASENet for single-class edge detection.
    
    Args:
        nclasses: Number of classes (should be 1)
        feat_chans: Feature channels from backbone
        
    Returns:
        model: CASENetSingleClass model
    """
    return CASENetSingleClass(nclasses=nclasses, feat_chans=feat_chans)
