import tensorflow as tf
from models.vgg16_detector import build_model
from training.loss import iou_loss
from utils.config import LEARNING_RATE, EPOCHS, MODEL_PATH

model = build_model()
model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss=iou_loss
)

# Dummy placeholders for illustration
X_train = tf.random.uniform((32,224,224,3))
y_train = tf.random.uniform((32,4))

model.fit(X_train, y_train, epochs=EPOCHS)
model.save(MODEL_PATH)
