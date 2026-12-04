import cv2
import numpy as np
import tensorflow as tf

import config


def make_gradcam(model, batch, class_idx=None, layer_name=config.LAST_CONV_LAYER):
    """Returns (heatmap in [0,1], predicted probs, class index used)."""
    grad_model = tf.keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv, preds = grad_model(batch, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1)).numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, preds[0].numpy(), class_idx


def overlay(rgb_uint8, cam, alpha=0.45):
    h, w = rgb_uint8.shape[:2]
    heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (w, h))), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb_uint8, 1 - alpha, heat, alpha, 0)
