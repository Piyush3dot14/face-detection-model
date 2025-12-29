import json
import numpy as np

def parse_labelme(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    boxes = []
    for shape in data["shapes"]:
        points = np.array(shape["points"])
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        boxes.append([x_min, y_min, x_max, y_max])

    return np.array(boxes, dtype=np.float32)
