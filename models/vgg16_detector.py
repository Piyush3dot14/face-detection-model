import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Model

def build_model():
    base = VGG16(weights="imagenet", include_top=False, input_shape=(224,224,3))
    for layer in base.layers:
        layer.trainable = False

    x = Flatten()(base.output)
    x = Dense(256, activation="relu")(x)
    output = Dense(4, activation="sigmoid")(x)

    model = Model(inputs=base.input, outputs=output)
    return model
