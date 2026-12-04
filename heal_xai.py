"""HEAL-XAI: Harmonized and Adaptive Learning.

Idea (recall-driven, for medical screening where a missed disease is costly):
  1. Harmonized loss  = class-weighted focal loss with label smoothing
                        (blends easy-sample down-weighting with calibrated targets).
  2. Adaptive weights = after every epoch, per-class validation recall is measured;
                        classes with recall below the macro average get a larger loss weight.
  3. Adaptive gamma   = focal gamma grows as macro recall drops, so training focuses on
                        hard samples more when the model is still weak.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras


class HarmonizedFocalLoss(keras.losses.Loss):
    def __init__(self, n_classes, gamma=2.0, label_smoothing=0.05, name="heal_loss"):
        super().__init__(name=name)
        self.n = n_classes
        self.ls = label_smoothing
        self.class_w = tf.Variable(tf.ones(n_classes), trainable=False, dtype=tf.float32)
        self.gamma = tf.Variable(gamma, trainable=False, dtype=tf.float32)

    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        y_true = y_true * (1.0 - self.ls) + self.ls / self.n
        ce = -y_true * tf.math.log(y_pred)
        focal = tf.pow(1.0 - y_pred, self.gamma)
        return tf.reduce_sum(self.class_w[None, :] * focal * ce, axis=-1)


class RecallMonitor(keras.callbacks.Callback):
    """Logs val_macro_recall every epoch; if loss_fn is given, applies HEAL-XAI adaptation."""

    def __init__(self, val_ds, loss_fn=None, eta=1.0, gamma_range=(1.0, 3.0)):
        super().__init__()
        self.val_ds, self.loss_fn, self.eta, self.gr = val_ds, loss_fn, eta, gamma_range
        self.y_true = np.concatenate([np.argmax(y.numpy(), 1) for _, y in val_ds])

    def on_epoch_end(self, epoch, logs=None):
        y_pred = np.argmax(self.model.predict(self.val_ds, verbose=0), 1)
        n = int(self.y_true.max()) + 1
        recalls = np.array([(y_pred[self.y_true == c] == c).mean() if (self.y_true == c).any() else 0.0
                            for c in range(n)])
        macro = float(recalls.mean())
        logs["val_macro_recall"] = macro
        if self.loss_fn is not None:
            w = self.loss_fn.class_w.numpy() * np.exp(self.eta * (macro - recalls))
            w = np.clip(w, 0.5, 5.0)
            self.loss_fn.class_w.assign(w / w.mean())
            self.loss_fn.gamma.assign(self.gr[0] + (self.gr[1] - self.gr[0]) * (1.0 - macro))
            print(f"  HEAL-XAI weights={np.round(self.loss_fn.class_w.numpy(), 2)} "
                  f"gamma={float(self.loss_fn.gamma.numpy()):.2f}")
