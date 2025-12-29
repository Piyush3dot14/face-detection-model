import tensorflow as tf

def iou_loss(y_true, y_pred):
    xA = tf.maximum(y_true[...,0], y_pred[...,0])
    yA = tf.maximum(y_true[...,1], y_pred[...,1])
    xB = tf.minimum(y_true[...,2], y_pred[...,2])
    yB = tf.minimum(y_true[...,3], y_pred[...,3])

    inter = tf.maximum(0.0, xB - xA) * tf.maximum(0.0, yB - yA)
    boxA = (y_true[...,2] - y_true[...,0]) * (y_true[...,3] - y_true[...,1])
    boxB = (y_pred[...,2] - y_pred[...,0]) * (y_pred[...,3] - y_pred[...,1])

    union = boxA + boxB - inter
    iou = inter / (union + 1e-6)

    return 1 - tf.reduce_mean(iou)
