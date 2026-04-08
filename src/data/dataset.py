import os
import random
from typing import List, Tuple, Dict
import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from src.data.preprocessing import preprocess_mammogram
from src.data.augmentations import get_transforms

CLASS_NAMES = ["normal", "benign", "malignant"]
CLASS_MAP = {c: i for i, c in enumerate(CLASS_NAMES)}

def load_samples(root_dir: str, binary_mode: bool = False) -> List[Tuple[str, int]]:
    """
    Reads all images and labels from the data directory tree.
    If binary_mode=True, benign(1) and malignant(2) are both mapped to 1 (Abnormal).
    This gives a simpler Normal(0) vs Abnormal(1) binary task.
    """
    samples = []
    for cls_name in CLASS_NAMES:
        cls_dir = os.path.join(root_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        label = CLASS_MAP[cls_name]
        if binary_mode and label > 0:
            label = 1   # benign and malignant both → Abnormal
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith((".pgm", ".png", ".jpg")):
                samples.append((os.path.join(cls_dir, fname), label))
    return samples

def stratified_split(samples: List[Tuple[str, int]], val_ratio: float, test_ratio: float, seed: int) -> Tuple[List, List, List]:
    """Splits samples into train, val, and test stratified by class label."""
    labels = [s[1] for s in samples]
    
    # First split off the test set
    train_val_samples, test_samples, train_val_labels, _ = train_test_split(
        samples, labels, test_size=test_ratio, stratify=labels, random_state=seed
    )
    
    # Now split the remainder into train and val
    val_rel_ratio = val_ratio / (1.0 - test_ratio)
    train_samples, val_samples = train_test_split(
        train_val_samples, test_size=val_rel_ratio, stratify=train_val_labels, random_state=seed
    )
    return train_samples, val_samples, test_samples

class MIASDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transforms=None, apply_clahe: bool=True, extract_roi: bool=True):
        self.samples = samples
        self.transforms = transforms
        self.apply_clahe = apply_clahe
        self.extract_roi = extract_roi

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        
        # 1. Preprocess: Read + ROI + CLAHE -> returns (H, W, 3) RGB numpy array
        img = preprocess_mammogram(img_path, apply_clahe=self.apply_clahe, extract_roi=self.extract_roi)
        
        # 2. Augmentations
        if self.transforms is not None:
            augmented = self.transforms(image=img)
            img = augmented["image"]
            
        # img is a FloatTensor if ToTensorV2 is used, target is long
        return img, torch.tensor(label, dtype=torch.long)

def _get_sampler(samples: List[Tuple[str, int]]) -> WeightedRandomSampler:
    labels = [s[1] for s in samples]
    num_classes = len(set(labels))   # dynamic — works for both 2 and 3 class modes
    counts = {i: labels.count(i) for i in range(num_classes)}
    
    # Weight is inversely proportional to class frequency
    total = len(samples)
    class_weights = {i: total / (c + 1e-6) for i, c in counts.items()}
    
    sample_weights = [class_weights[lbl] for lbl in labels]
    
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )

def build_dataloaders(
    root_dir:       str   = "./data",
    batch_size:     int   = 16,
    num_workers:    int   = 4,
    image_size:     int   = 224,
    val_ratio:      float = 0.10,
    test_ratio:     float = 0.10,
    apply_clahe:    bool  = True,
    extract_roi:    bool  = True,
    use_weighted_sampler: bool = True,
    pin_memory:     bool  = True,
    seed:           int   = 42,
    persistent_workers: bool = False,
    binary_mode:    bool  = False,   # NEW: Normal vs Abnormal (2-class)
    cfg:            dict  = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    
    print(f"\nLoading dataset from: {os.path.abspath(root_dir)}")
    print(f"Mode: {'Binary (Normal vs Abnormal)' if binary_mode else '3-class (Normal/Benign/Malignant)'}")
    all_samples = load_samples(root_dir, binary_mode=binary_mode)
    print(f"Total images found: {len(all_samples)}")
    
    train_s, val_s, test_s = stratified_split(
        all_samples,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    
    train_transform = get_transforms("train", image_size=image_size, cfg=cfg)
    val_transform   = get_transforms("val",   image_size=image_size, cfg=cfg)
    test_transform  = get_transforms("val",   image_size=image_size, cfg=cfg)
    
    train_dataset = MIASDataset(train_s, transforms=train_transform, apply_clahe=apply_clahe, extract_roi=extract_roi)
    val_dataset   = MIASDataset(val_s,   transforms=val_transform,   apply_clahe=apply_clahe, extract_roi=extract_roi)
    test_dataset  = MIASDataset(test_s,  transforms=test_transform,  apply_clahe=apply_clahe, extract_roi=extract_roi)
    
    sampler = _get_sampler(train_s) if use_weighted_sampler else None
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False if sampler else True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers
    )
    
    return train_loader, val_loader, test_loader
