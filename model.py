from tensorflow import keras
from tensorflow.keras.applications import EfficientNetB0

import config


def build_model(n_classes):
    base = EfficientNetB0(include_top=False, weights=config.WEIGHTS,
                          input_shape=(*config.IMG_SIZE, 3))
    x = keras.layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = keras.layers.Dropout(0.3, name="drop")(x)
    out = keras.layers.Dense(n_classes, activation="softmax", name="pred")(x)
    return keras.Model(base.input, out, name="effnetb0_lung")


def set_trainable(model, phase):
    base_layers = model.layers[:-3]
    for l in base_layers:
        l.trainable = False
    if phase == "finetune":
        for l in base_layers[-config.FT_LAYERS:]:
            if not isinstance(l, keras.layers.BatchNormalization):
                l.trainable = True
