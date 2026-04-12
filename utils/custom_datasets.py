# coding:utf-8
"""
Custom dataset for semantic edge detection with single class.
Image size: 1200x1600
Label: binary mask where background=0, edge=255
"""
from torch.utils.data import Dataset
import cv2
import random
import os
import numpy as np
import torch


class CustomEdgeDataset(Dataset):
    """
    Custom dataset for single-class semantic edge detection.
    
    Args:
        root: Root directory of the dataset
        flist: Path to the file list (.lst file)
        crop_size: Size for cropping during training
        is_train: Whether this is for training (includes augmentation)
    """
    def __init__(self, root, flist, crop_size=512, is_train=True):
        self.root = root
        flist = os.path.join(root, flist)
        self.imlist = self.default_flist_reader(flist)
        self.crop_size = crop_size
        self.is_train = is_train
        self.mean_value = (104.008, 116.669, 122.675)  # BGR
        self.nclasses = 1  # Single class for edge detection
        
    def default_flist_reader(self, flist):
        """
        Read file list from .lst file.
        Format: [image_path, label_path] per line or as a list
        """
        imlist = []
        with open(flist, 'r') as rf:
            content = rf.read().strip()
            # Try to parse as JSON-like list format
            if content.startswith('['):
                import json
                try:
                    # Handle the format like: [["img1.png", "label1.png"], ["img2.png", "label2.png"]]
                    data = json.loads(content.replace('\t', '').replace('\n', ','))
                    for item in data:
                        if len(item) >= 2:
                            impath = item[0].strip('../')
                            imlabel = item[1].strip('../')
                            imlist.append((impath, imlabel))
                except:
                    # If JSON parsing fails, fall back to line-by-line
                    pass
            
            # Line-by-line reading as fallback
            if len(imlist) == 0:
                rf.seek(0)
                for line in rf.readlines():
                    splitted = line.strip().split()
                    if len(splitted) >= 2:
                        impath = splitted[0].strip('../')
                        imlabel = splitted[1].strip('../')
                        imlist.append((impath, imlabel))
                    elif len(splitted) == 1:
                        impath = splitted[0].strip('../')
                        imlabel = None
                        imlist.append((impath, imlabel))
        return imlist
    
    def load_binary_label(self, label_path, h, w):
        """
        Load binary label image and convert to channel masks.
        Label format: background=0, edge=255
        Returns: (H, W, C) array where C=1 for single class
        """
        label_img = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if label_img is None:
            raise ValueError(f"Cannot read label image: {label_path}")
        
        # Resize if needed
        if label_img.shape[0] != h or label_img.shape[1] != w:
            label_img = cv2.resize(label_img, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # Convert to binary mask (0 or 1)
        # Edge pixels are 255, background is 0
        binary_mask = (label_img > 127).astype(np.float32)
        
        # Expand to (H, W, 1) for single channel
        if len(binary_mask.shape) == 2:
            binary_mask = binary_mask[:, :, np.newaxis]
        
        return binary_mask
    
    def my_transform(self, input_, target, seg):
        """Apply transformations for training"""
        if self.is_train:
            # Random horizontal flip
            if random.random() < 0.5:
                input_ = np.fliplr(input_)
                target = np.fliplr(target)
                seg = np.fliplr(seg)
            
            # Random vertical flip
            if random.random() < 0.5:
                input_ = np.flipud(input_)
                target = np.flipud(target)
                seg = np.flipud(seg)
        
        return input_, target, seg
    
    def auto_crop(self, crop_size, input_, target, seg, is_fix=False):
        """Crop images to crop_size"""
        img_height, img_width = input_.shape[0], input_.shape[1]
        
        # Pad if image is smaller than crop_size
        pad_height = max(crop_size - img_height, 0)
        pad_width = max(crop_size - img_width, 0)
        
        if pad_height > 0 or pad_width > 0:
            input_ = cv2.copyMakeBorder(input_, 0, pad_height, 0, pad_width, 
                                       cv2.BORDER_CONSTANT, value=0)
            target = cv2.copyMakeBorder(target, 0, pad_height, 0, pad_width, 
                                       cv2.BORDER_CONSTANT, value=[255])
            seg = cv2.copyMakeBorder(seg, 0, pad_height, 0, pad_width, 
                                    cv2.BORDER_CONSTANT, value=255)
        
        height, width = input_.shape[0], input_.shape[1]
        
        if is_fix or not self.is_train:
            transX = 0
            transY = 0
        else:
            transX = random.randint(0, max(0, width - crop_size))
            transY = random.randint(0, max(0, height - crop_size))
        
        input_ = input_[transY:transY + crop_size, transX:transX + crop_size, :]
        target = target[transY:transY + crop_size, transX:transX + crop_size, :]
        seg = seg[transY:transY + crop_size, transX:transX + crop_size]
        
        return input_, target, seg
    
    def __getitem__(self, index):
        impath, labelpath = self.imlist[index]
        
        # Construct full paths
        if not os.path.isabs(impath):
            impath = os.path.join(self.root, impath)
        if labelpath and not os.path.isabs(labelpath):
            labelpath = os.path.join(self.root, labelpath)
        
        # Load image - ensure it's 3-channel BGR
        image = cv2.imread(impath, cv2.IMREAD_COLOR).astype(np.float32)
        if image is None:
            raise ValueError(f"Cannot read image: {impath}")
        
        # Ensure image has 3 channels
        if len(image.shape) == 2:
            # Grayscale image, convert to 3 channels
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            # RGBA image, convert to RGB (discard alpha channel)
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        
        height, width = image.shape[0], image.shape[1]
        
        # Normalize image
        image -= np.array(self.mean_value)
        
        # Load label
        if labelpath:
            gt = self.load_binary_label(labelpath, height, width)
        else:
            # Create dummy label if not provided
            gt = np.zeros((height, width, 1), dtype=np.float32)
        
        # Create segmentation mask (all background for edge-only task)
        seg = np.zeros((height, width), dtype=np.int64)
        
        # Apply transforms
        image, gt, seg = self.my_transform(image, gt, seg)
        
        # Crop if needed
        if self.is_train or self.crop_size:
            image, gt, seg = self.auto_crop(self.crop_size, image, gt, seg, is_fix=not self.is_train)
        
        # Convert to tensor format (C, H, W)
        image = image.transpose((2, 0, 1))  # HxWx3 -> 3xHxW
        gt = gt.transpose((2, 0, 1))  # HxWx1 -> 1xHxW
        
        # Edge is the same as gt for single class
        edge = gt[0]  # (H, W)
        
        # Ensure arrays are contiguous in memory (fix negative strides issue)
        image = np.ascontiguousarray(image)
        gt = np.ascontiguousarray(gt)
        seg = np.ascontiguousarray(seg)
        edge = np.ascontiguousarray(edge)
        
        # Convert to torch tensors
        image = torch.from_numpy(image)
        gt = torch.from_numpy(gt)
        seg = torch.from_numpy(seg)
        edge = torch.from_numpy(edge).unsqueeze(0)  # (1, H, W)
        
        image_info = {'impath': impath, 'gtpath': labelpath, 'orig_size': (height, width)}
        
        return image, gt, seg, edge, image_info
    
    def __len__(self):
        return len(self.imlist)
    
    def train_data(self, index):
        """Get data for validation/testing without augmentation"""
        input_, target, seg, edge, _ = self.__getitem__(index)
        input_ = input_.unsqueeze(dim=0)  # 1x3xHxW
        target = target.unsqueeze(dim=0)  # 1x1xHxW
        seg = seg.unsqueeze(dim=0)  # 1xHxW
        edge = edge.unsqueeze(dim=0)  # 1x1xHxW
        return input_, target, seg, edge


class CustomEdgeTrain(CustomEdgeDataset):
    """Training dataset with augmentation"""
    def __init__(self, root, flist, crop_size=512):
        super(CustomEdgeTrain, self).__init__(root, flist, crop_size=crop_size, is_train=True)


class CustomEdgeVal(CustomEdgeDataset):
    """Validation dataset without augmentation"""
    def __init__(self, root, flist, crop_size=512):
        super(CustomEdgeVal, self).__init__(root, flist, crop_size=crop_size, is_train=False)


class CustomEdgeTest(CustomEdgeDataset):
    """Test dataset without augmentation"""
    def __init__(self, root, flist, crop_size=None):
        super(CustomEdgeTest, self).__init__(root, flist, crop_size=crop_size, is_train=False)


if __name__ == '__main__':
    from torch.utils.data import DataLoader
    
    # Test the dataset
    root = "/path/to/your/dataset"
    flist = "image_train.lst"
    
    dataset = CustomEdgeTrain(root, flist, crop_size=512)
    loader = DataLoader(dataset, num_workers=4, batch_size=2, shuffle=True, drop_last=True)
    
    for i, (images, labels, segs, edges, info) in enumerate(loader):
        print(f"Batch {i}:")
        print(f"  Image shape: {images.shape}")
        print(f"  Label shape: {labels.shape}")
        print(f"  Seg shape: {segs.shape}")
        print(f"  Edge shape: {edges.shape}")
        if i >= 2:
            break
    
    print("Dataset test completed!")
