"""Train and evaluate the skin disease classifier used by Applet.ipynb.

Expected dataset layout (one folder per class, names are case-insensitive):

    data/
      Acne/       *.jpg, *.jpeg, *.png
      Melanoma/
      Psoriasis/
      Rosacea/
      Vitiligo/

Class folders may also sit inside train/ and test/ folders. They are pooled,
copies are removed, and a fresh split is made, because ready-made splits often
have the same photo on both sides.

Usage:
    python train.py --data data

Writes the model to Skin_Diseases.h5 (backing up any existing file) and the
test-set results to reports/.
"""

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# These must match Applet.ipynb: the app maps output index -> name by position.
CLASSES = ["Acne", "Melanoma", "Psoriasis", "Rosacea", "Vitiligo"]
IMG_SIZE = (224, 224)
EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_IMAGES_PER_CLASS = 10
NEAR_DUPLICATE_BITS = 10  # of 256; fingerprints this close are resized/recompressed copies


def parse_args():
    p = argparse.ArgumentParser(description="Train the skin disease classifier.")
    p.add_argument("--data", type=Path, default=Path("data"), help="folder with one subfolder per class")
    p.add_argument("--output", type=Path, default=Path("Skin_Diseases.h5"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--epochs", type=int, default=20, help="max epochs for the new output layer")
    p.add_argument("--fine-tune-epochs", type=int, default=15, help="max fine-tuning epochs (0 to skip)")
    p.add_argument("--fine-tune-layers", type=int, default=30, help="how many top MobileNetV2 layers to unfreeze")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.epochs < 1 or args.fine_tune_epochs < 0 or args.fine_tune_layers < 1 or args.batch_size < 1:
        p.error("epochs, fine-tune-layers and batch-size must be >= 1; fine-tune-epochs must be >= 0")
    return args


def fingerprint(img):
    """256-bit difference hash: barely changes when a photo is resized or recompressed."""
    gray = np.asarray(img.convert("L").resize((17, 16), Image.Resampling.LANCZOS)).astype(int)
    return (gray[:, 1:] > gray[:, :-1]).ravel()


def drop_near_duplicates(paths, labels, prints):
    """Keep the first image of each group of near-identical ones."""
    kept = []
    for i in range(len(paths)):
        if not kept or (prints[kept] != prints[i]).sum(axis=1).min() > NEAR_DUPLICATE_BITS:
            kept.append(i)
    return paths[kept], labels[kept]


def find_images(data_dir):
    """Return (paths, labels), skipping unreadable files and duplicates.

    Duplicates matter: the same photo in both train and test inflates the score.
    """
    if not data_dir.is_dir():
        raise SystemExit(f"Dataset folder not found: {data_dir.resolve()}\n\n{__doc__}")

    subfolders = sorted(d for d in data_dir.rglob("*") if d.is_dir())
    folders = {c: [d for d in subfolders if d.name.lower() == c.lower()] for c in CLASSES}
    missing = [c for c in CLASSES if not folders[c]]
    if missing:
        raise SystemExit(f"Missing class folders in {data_dir}: {', '.join(missing)}")

    seen = {}  # content hash -> (path, label, fingerprint)
    conflicts = set()
    unreadable = duplicates = 0
    for label, name in enumerate(CLASSES):
        for path in [f for d in folders[name] for f in sorted(d.rglob("*"))]:
            if path.suffix.lower() not in EXTENSIONS or not path.is_file():
                continue
            try:
                with Image.open(path) as img:
                    print_bits = fingerprint(img.convert("RGB"))
            except Exception as e:
                print(f"  skipping unreadable image {path}: {e}")
                unreadable += 1
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                duplicates += 1
                if seen[digest][1] != label:
                    conflicts.add(digest)
                    print(f"  same image under two classes, dropping both: {seen[digest][0]} and {path}")
                continue
            seen[digest] = (str(path), label, print_bits)

    items = [item for digest, item in seen.items() if digest not in conflicts]
    paths = np.array([p for p, _, _ in items])
    labels = np.array([l for _, l, _ in items], dtype=np.int32)
    exact = len(paths)
    paths, labels = drop_near_duplicates(paths, labels, np.array([b for _, _, b in items]))

    print(
        f"Found {len(paths)} usable images (skipped {unreadable} unreadable, "
        f"{duplicates} exact and {exact - len(paths)} near duplicates)"
    )
    counts = np.bincount(labels, minlength=len(CLASSES))
    for name, count in zip(CLASSES, counts):
        print(f"  {name:<10} {count}")
    if counts.min() < MIN_IMAGES_PER_CLASS:
        raise SystemExit(f"Every class needs at least {MIN_IMAGES_PER_CLASS} images (ideally several hundred).")
    return paths, labels


def split(paths, labels, seed):
    """Stratified 70% train / 15% validation / 15% test."""
    x_train, x_rest, y_train, y_rest = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=seed
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def load_image(path):
    # Same loader as the Flask app, so training and prediction see identical pixels.
    img = tf.keras.utils.load_img(path.decode(), target_size=IMG_SIZE)
    return np.asarray(img, dtype=np.uint8)


def make_dataset(paths, labels, batch_size, seed, training=False):
    def load(path, label):
        img = tf.numpy_function(load_image, [path], tf.uint8)
        img.set_shape((*IMG_SIZE, 3))
        return img, tf.one_hot(label, len(CLASSES))

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(paths), seed=seed)
    ds = ds.batch(batch_size).map(lambda x, y: (tf.cast(x, tf.float32), y))

    if training:
        # No hue/saturation changes: colour is diagnostic for these conditions.
        augment = tf.keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(0.1, seed=seed),
            layers.RandomZoom(0.15, seed=seed),
            layers.RandomBrightness(0.1, value_range=(0, 255), seed=seed),
        ])
        ds = ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)

    # The app calls preprocess_input itself, so it stays outside the saved model.
    return ds.map(lambda x, y: (preprocess_input(x), y)).prefetch(tf.data.AUTOTUNE)


def build_model():
    base = tf.keras.applications.MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)  # keep BatchNorm statistics fixed, also when fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def fit(model, train_ds, val_ds, epochs, learning_rate, class_weight):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight, callbacks=[early_stop])
    return model.evaluate(val_ds, verbose=0)[0]


def evaluate(model, test_ds, y_test, reports_dir):
    y_pred = model.predict(test_ds, verbose=0).argmax(axis=1)
    ids = list(range(len(CLASSES)))
    options = dict(labels=ids, target_names=CLASSES, zero_division=0)
    metrics = classification_report(y_test, y_pred, output_dict=True, **options)
    matrix = confusion_matrix(y_test, y_pred, labels=ids)
    metrics["majority_class_baseline"] = float(np.bincount(y_test).max() / len(y_test))
    metrics["confusion_matrix"] = {"classes": CLASSES, "rows_true_cols_predicted": matrix.tolist()}

    print("\nTest set results")
    print(classification_report(y_test, y_pred, digits=3, **options))
    print(f"Baseline accuracy (always guess the most common class): {metrics['majority_class_baseline']:.3f}")
    melanoma = CLASSES.index("Melanoma")
    print(f"Melanomas missed: {matrix[melanoma].sum() - matrix[melanoma, melanoma]} of {matrix[melanoma].sum()}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(ax=ax, cmap="Blues", xticks_rotation=45)
    ax.set_title("Test set confusion matrix")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def save_model(model, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = output.with_name(f"{output.stem}.backup-{stamp}{output.suffix}")
        shutil.copy2(output, backup)
        print(f"Backed up the previous model to {backup}")
    model.save(output, include_optimizer=False)
    print(f"Saved model to {output}")


def main():
    args = parse_args()
    if args.output.suffix not in {".h5", ".keras"}:
        raise SystemExit("--output must end in .h5 or .keras")
    tf.keras.utils.set_random_seed(args.seed)

    paths, labels = find_images(args.data)
    train, val, test = split(paths, labels, args.seed)
    print(f"Split: {len(train[0])} train / {len(val[0])} validation / {len(test[0])} test")

    train_ds = make_dataset(*train, args.batch_size, args.seed, training=True)
    val_ds = make_dataset(*val, args.batch_size, args.seed)
    test_ds = make_dataset(*test, args.batch_size, args.seed)

    # Give rare classes more weight so the model can't just favour common ones.
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=train[1])
    class_weight = {i: float(w) for i, w in enumerate(weights)}

    model, base = build_model()
    print("\nStage 1: training the new output layer")
    head_loss = fit(model, train_ds, val_ds, args.epochs, 1e-3, class_weight)

    if args.fine_tune_epochs:
        print(f"\nStage 2: fine-tuning the top {args.fine_tune_layers} MobileNetV2 layers")
        head_weights = [(v, v.numpy()) for v in model.variables]
        base.trainable = True
        for layer in base.layers[:-args.fine_tune_layers]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        tuned_loss = fit(model, train_ds, val_ds, args.fine_tune_epochs, 1e-5, class_weight)
        print(f"Validation loss: {head_loss:.4f} before fine-tuning, {tuned_loss:.4f} after")
        if tuned_loss > head_loss:
            print("Fine-tuning did not help; keeping the stage 1 weights")
            for variable, value in head_weights:
                variable.assign(value)

    save_model(model, args.output)
    evaluate(model, test_ds, test[1], args.reports)
    print(f"Reports written to {args.reports}/")


if __name__ == "__main__":
    main()
