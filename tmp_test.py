import numpy as np
from src.data.augmentations import get_transforms

transform = get_transforms("val", image_size=224)
proc = np.zeros((512, 512, 3), dtype=np.uint8)
try:
    tensor = transform(image=proc)["image"].unsqueeze(0)
    print("Augmentations transform successful!", tensor.shape)
except Exception as e:
    print("Error during transform:", type(e).__name__, e)

import cv2
from src.data.preprocessing import preprocess_mammogram
try:
    img = preprocess_mammogram("data/raw/mdb001.pgm")
    print("Preprocessing successful!", img.shape)
except Exception as e:
    print("Error during preprocessing:", type(e).__name__, e)
