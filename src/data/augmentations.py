import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

def get_transforms(phase: str = "train", image_size: int = 224, cfg: dict = None) -> A.Compose:
    """
    Get albumentations transforms for train, val, or test phase.
    """
    if cfg is None:
        cfg = {}
        
    aug_cfg = cfg.get("augmentation", {}).get(phase, {})
    
    if phase == "train" and not aug_cfg.get("resize_only", False):
        p_hflip = aug_cfg.get("horizontal_flip", 0.5)
        p_vflip = aug_cfg.get("vertical_flip", 0.3)
        rot     = aug_cfg.get("rotation_limit", 20)
        br_lim  = aug_cfg.get("brightness_limit", 0.2)
        co_lim  = aug_cfg.get("contrast_limit", 0.2)
        bl_lim  = aug_cfg.get("blur_limit", 3)
        
        transforms = A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=p_hflip),
            A.VerticalFlip(p=p_vflip),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=rot, p=0.7),
            A.RandomBrightnessContrast(brightness_limit=br_lim, contrast_limit=co_lim, p=0.5),
            A.Blur(blur_limit=bl_lim, p=0.2),
            A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.2) if aug_cfg.get("elastic_transform") else A.NoOp(),
            A.GridDistortion(p=0.2) if aug_cfg.get("grid_distortion") else A.NoOp(),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        # Validation, Test, or inference (resize and normalize only)
        transforms = A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
        
    return transforms
