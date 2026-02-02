import torchvision.transforms as T
import numpy as np
import cv2
from PIL import Image

def get_transforms(image_height, image_width):
    train_transform = PolypTransform(size=image_height) # Assuming square for simplicity or update PolypTransform
    val_transforms = PolypTransform(size=image_height)
    return train_transform, val_transforms

class PolypTransform:
    def __init__(self, size=256):
        self.size = size
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def clahe(self, image):
        img = np.array(image)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return Image.fromarray(cv2.cvtColor(limg, cv2.COLOR_LAB2RGB))

    def __call__(self, image, mask):
        # image and mask are numpy arrays (H, W, C) and (H, W) or PIL
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        if isinstance(mask, np.ndarray):
            mask = Image.fromarray(mask.astype(np.uint8))

        image = self.clahe(image)

        image = T.Resize((self.size, self.size))(image)
        mask = T.Resize((self.size, self.size))(mask)

        image = T.ToTensor()(image)
        mask = T.ToTensor()(mask)

        image = self.normalize(image)

        return {"image": image, "mask": mask}
