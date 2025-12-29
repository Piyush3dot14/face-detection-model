import numpy as np

def non_max_suppression(boxes, scores, threshold):
    idxs = np.argsort(scores)[::-1]
    keep = []

    while idxs.size > 0:
        i = idxs[0]
        keep.append(i)

        rest = idxs[1:]
        ious = []

        for j in rest:
            xA = max(boxes[i][0], boxes[j][0])
            yA = max(boxes[i][1], boxes[j][1])
            xB = min(boxes[i][2], boxes[j][2])
            yB = min(boxes[i][3], boxes[j][3])

            inter = max(0, xB-xA) * max(0, yB-yA)
            union = (
                (boxes[i][2]-boxes[i][0])*(boxes[i][3]-boxes[i][1]) +
                (boxes[j][2]-boxes[j][0])*(boxes[j][3]-boxes[j][1]) - inter
            )
            ious.append(inter / (union + 1e-6))

        idxs = rest[np.array(ious) < threshold]

    return keep
