"""Dataset discovery (any folder layout), cleaning, splitting and balanced augmentation."""
import json
import random
import shutil
import zipfile
from pathlib import Path

import tensorflow as tf
from PIL import Image

import config

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
ALIASES = {"train": ["train", "training"], "val": ["val", "valid", "validation"], "test": ["test", "testing"]}


def extract_zip(zip_file, dest=config.UPLOAD_DIR):
    """Extract an uploaded zip (path or file-like) into a fresh folder."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(zip_file) as z:
        for m in z.infolist():
            if m.filename.startswith("__MACOSX") or ".." in Path(m.filename).parts:
                continue
            z.extract(m, dest)
    return dest


def _images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXTS and not p.name.startswith("."))


def _subdirs(p):
    return sorted(d for d in Path(p).iterdir() if d.is_dir() and not d.name.startswith((".", "__")))


def _find_root(src):
    """Descend through wrapper folders until we reach class folders or train/val/test."""
    src = Path(src)
    known = {n for names in ALIASES.values() for n in names}
    for _ in range(5):
        subs = _subdirs(src)
        has_files = any(p.suffix.lower() in EXTS for p in src.iterdir() if p.is_file())
        if len(subs) == 1 and not has_files and subs[0].name.lower() not in known:
            src = subs[0]
        else:
            break
    return src


def _pick(root, key):
    for d in _subdirs(root):
        if d.name.lower() in ALIASES[key]:
            return d
    return None


def _is_ok(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def _split(items, fractions, rng):
    """Stratified split of [(path, label)] into len(fractions)+1 parts is done per class by caller."""
    items = items[:]
    rng.shuffle(items)
    n = len(items)
    out, start = [], 0
    for f in fractions:
        k = max(1, round(n * f)) if n >= 3 else 0
        out.append(items[start:start + k])
        start += k
    out.append(items[start:])
    return out


def discover(src, verify=True):
    """Returns (class_names, {'train':[(path,idx)], 'val':[...], 'test':[...]}, info dict)."""
    rng = random.Random(config.SEED)
    root = _find_root(src)
    tr, va, te = _pick(root, "train"), _pick(root, "val"), _pick(root, "test")
    info = {"root": str(root), "layout": "", "removed_corrupt": 0}

    def collect(base, classes):
        out = []
        for i, c in enumerate(classes):
            d = base / c
            files = _images(d) if d.exists() else []
            if verify:
                good = [f for f in files if _is_ok(f)]
                info["removed_corrupt"] += len(files) - len(good)
                files = good
            out += [(str(f), i) for f in files]
        return out

    if tr is not None:
        classes = [d.name for d in _subdirs(tr)]
        splits = {"train": collect(tr, classes),
                  "val": collect(va, classes) if va else [],
                  "test": collect(te, classes) if te else []}
        info["layout"] = "train/val/test folders"
        # carve missing splits out of train (stratified)
        for key, frac in (("val", 0.15), ("test", 0.15)):
            if not splits[key]:
                keep, take = [], []
                for i in range(len(classes)):
                    cls_items = [x for x in splits["train"] if x[1] == i]
                    t, k = _split(cls_items, [frac], rng)
                    take += t
                    keep += k
                splits["train"], splits[key] = keep, take
                info["layout"] += f" ({key} carved from train)"
    else:
        classes = [d.name for d in _subdirs(root) if _images(d)]
        if len(classes) < 2:
            raise ValueError("Could not find at least 2 class folders containing images.")
        allitems = collect(root, classes)
        splits = {"train": [], "val": [], "test": []}
        for i in range(len(classes)):
            t, v, s = _split([x for x in allitems if x[1] == i], [0.70, 0.15], rng)
            splits["train"] += t; splits["val"] += v; splits["test"] += s
        info["layout"] = "class folders (auto split 70/15/15)"

    if len(classes) < 2:
        raise ValueError("Need at least 2 classes.")
    for k, v in splits.items():
        if not v:
            raise ValueError(f"The '{k}' split is empty - each class needs at least ~7 images.")
    info["counts"] = {k: {classes[i]: sum(1 for x in v if x[1] == i) for i in range(len(classes))}
                      for k, v in splits.items()}
    return classes, splits, info


def _load(path, label, n):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.cast(tf.image.resize(img, config.IMG_SIZE), tf.float32)   # EfficientNet rescales internally
    return img, tf.one_hot(label, n)


def make_train_ds(items, n_classes):
    """Class-balanced stream (oversampling) + augmentation."""
    per_class = []
    for i in range(n_classes):
        files = [p for p, l in items if l == i]
        ds = tf.data.Dataset.from_tensor_slices(files).shuffle(len(files), seed=config.SEED).repeat()
        per_class.append(ds.map(lambda f, i=i: (f, tf.constant(i, tf.int32)),
                                num_parallel_calls=tf.data.AUTOTUNE))
    ds = tf.data.Dataset.sample_from_datasets(per_class, weights=[1.0 / n_classes] * n_classes, seed=config.SEED)
    ds = ds.map(lambda f, l: _load(f, l, n_classes), num_parallel_calls=tf.data.AUTOTUNE)
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.06), tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomTranslation(0.05, 0.05), tf.keras.layers.RandomContrast(0.15)])
    ds = ds.batch(config.BATCH).map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE), max(1, len(items) // config.BATCH)


def make_eval_ds(items, n_classes):
    paths = [p for p, _ in items]
    labels = [l for _, l in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, l: _load(p, l, n_classes), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(config.BATCH).prefetch(tf.data.AUTOTUNE)


def build_datasets(classes, splits):
    n = len(classes)
    config.MODEL_DIR.mkdir(exist_ok=True)
    (config.MODEL_DIR / "class_names.json").write_text(json.dumps(classes))
    train_ds, steps = make_train_ds(splits["train"], n)
    return train_ds, steps, make_eval_ds(splits["val"], n), make_eval_ds(splits["test"], n)
