"""Training + evaluation, usable from the CLI and from the Streamlit app."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tensorflow import keras

import config
from data_utils import build_datasets
from heal_xai import HarmonizedFocalLoss, RecallMonitor
from model import build_model, set_trainable


class UIProgress(keras.callbacks.Callback):
    """Forwards epoch results to a function (Streamlit progress bar / console)."""
    def __init__(self, fn, tag, phase, total_epochs, offset):
        super().__init__()
        self.fn, self.tag, self.phase, self.total, self.offset = fn, tag, phase, total_epochs, offset

    def on_epoch_end(self, epoch, logs=None):
        self.fn({"tag": self.tag, "phase": self.phase, "epoch": self.offset + epoch + 1,
                 "total": self.total, **{k: float(v) for k, v in (logs or {}).items()}})


def evaluate(model, test_ds, class_names, tag):
    y_true = np.concatenate([np.argmax(y.numpy(), 1) for _, y in test_ds])
    probs = model.predict(test_ds, verbose=0)
    y_pred = probs.argmax(1)
    labels = list(range(len(class_names)))
    rep = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                output_dict=True, zero_division=0)
    try:
        auc = float(roc_auc_score(np.eye(len(class_names))[y_true], probs, average="macro", multi_class="ovr"))
    except ValueError:
        auc = None
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels, class_names, rotation=45, ha="right")
    ax.set_yticks(labels, class_names)
    for i in labels:
        for j in labels:
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix - {tag}")
    fig.tight_layout()
    fig.savefig(config.REPORT_DIR / f"{tag}_confusion.png", dpi=150)
    plt.close(fig)

    metrics = {"accuracy": rep["accuracy"], "macro_recall": rep["macro avg"]["recall"],
               "macro_precision": rep["macro avg"]["precision"], "macro_f1": rep["macro avg"]["f1-score"],
               "macro_auc": auc, "per_class_recall": {c: rep[c]["recall"] for c in class_names}}
    (config.REPORT_DIR / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def run(tag, heal, classes, splits, head_epochs=config.HEAD_EPOCHS, ft_epochs=config.FT_EPOCHS,
        progress=print):
    config.MODEL_DIR.mkdir(exist_ok=True)
    config.REPORT_DIR.mkdir(exist_ok=True)
    train_ds, steps, val_ds, test_ds = build_datasets(classes, splits)
    model = build_model(len(classes))
    loss = HarmonizedFocalLoss(len(classes)) if heal else "categorical_crossentropy"
    ckpt = str(config.MODEL_DIR / f"{tag}.weights.h5")
    total, offset = head_epochs + ft_epochs, 0

    for phase, epochs, lr in [("head", head_epochs, config.HEAD_LR), ("finetune", ft_epochs, config.FT_LR)]:
        if epochs <= 0:
            continue
        set_trainable(model, phase)
        model.compile(keras.optimizers.Adam(lr), loss=loss,
                      metrics=["accuracy", keras.metrics.Recall(name="recall")])
        cbs = [RecallMonitor(val_ds, loss_fn=loss if heal else None),        # must be first
               UIProgress(progress, tag, phase, total, offset),
               keras.callbacks.ModelCheckpoint(ckpt, monitor="val_macro_recall", mode="max",
                                               save_best_only=True, save_weights_only=True),
               keras.callbacks.ReduceLROnPlateau(monitor="val_macro_recall", mode="max",
                                                 factor=0.3, patience=2, min_lr=1e-6),
               keras.callbacks.EarlyStopping(monitor="val_macro_recall", mode="max", patience=4)]
        model.fit(train_ds, steps_per_epoch=steps, validation_data=val_ds, epochs=epochs,
                  callbacks=cbs, verbose=0)
        offset += epochs

    model.load_weights(ckpt)
    metrics = evaluate(model, test_ds, classes, tag)
    model.compile(loss="categorical_crossentropy")
    model.save(config.MODEL_DIR / f"{tag}.keras")
    return metrics


def run_many(mode, classes, splits, head_epochs, ft_epochs, progress=print):
    keras.utils.set_random_seed(config.SEED)
    results = {}
    if mode in ("baseline", "both"):
        results["baseline_efficientnetb0"] = run("baseline_efficientnetb0", False, classes, splits,
                                                 head_epochs, ft_epochs, progress)
    if mode in ("heal", "both"):
        results["heal_xai"] = run("heal_xai", True, classes, splits, head_epochs, ft_epochs, progress)
    path = config.REPORT_DIR / "comparison.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(results)
    path.write_text(json.dumps(old, indent=2))
    return results
