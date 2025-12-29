import cv2
import albumentations as A
import numpy as np
from utils.labelme_parser import parse_labelme
from utils.config import IMAGE_SIZE

augment = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.Rotate(limit=10, p=0.4)
])

def load_sample(image_path, annotation_path):
    image = cv2.imread(image_path)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

    boxes = parse_labelme(annotation_path)
    augmented = augment(image=image, bboxes=boxes)
    image = augmented["image"]

    image = image / 255.0
    return image, boxes
