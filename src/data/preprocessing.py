import cv2
import numpy as np
from PIL import Image

def preprocess_mammogram(image_path_or_array, apply_clahe: bool = True, extract_roi: bool = True):
    """
    Reads and preprocesses a mammogram image (CLAHE + ROI extraction).
    Returns a numpy array (H, W, 1) or (H, W, 3) if converted.
    """
    if isinstance(image_path_or_array, str):
        img = cv2.imread(image_path_or_array, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found: {image_path_or_array}")
    elif isinstance(image_path_or_array, np.ndarray):
        img = image_path_or_array
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        # Assume PIL or similar
        img = np.array(image_path_or_array)
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            
    if extract_roi:
        # Simple thresholding to find breast region
        _, thresh = cv2.threshold(img, 15, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) > 100:
                x, y, w, h = cv2.boundingRect(c)
                img = img[y:y+h, x:x+w]
            
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img = clahe.apply(img)
        
    # Convert to 3 channels since models (EfficientNet, ResNet) expect 3 channels
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img

def overlay_gradcam(image, heatmap, alpha=0.5):
    """
    Overlays a Grad-CAM heatmap onto the original image.
    """
    if isinstance(image, str):
        image = cv2.imread(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif isinstance(image, np.ndarray):
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
    return overlay

def tensor_to_numpy(tensor):
    """Converts a normalized PyTorch tensor back to a displayable numpy image."""
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    # Undo ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = img * std + mean
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img
