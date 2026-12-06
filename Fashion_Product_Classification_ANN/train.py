"""Train a dense ANN on Fashion-MNIST and compare it with a linear baseline."""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

print("Loading Fashion-MNIST...")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train_flat = x_train.reshape(-1, 784)
x_test_flat = x_test.reshape(-1, 784)

print("Training simple baseline (linear SGD classifier)...")
baseline = SGDClassifier(loss="log_loss", max_iter=25, tol=1e-3,
                         random_state=42, learning_rate="optimal")
baseline.fit(x_train_flat, y_train)
baseline_pred = baseline.predict(x_test_flat)
baseline_acc = accuracy_score(y_test, baseline_pred)

print("Building and training dense ANN...")
ann = models.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.25),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.20),
    layers.Dense(10, activation="softmax")
])
ann.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
            metrics=["accuracy"])
ann.summary()
ann.fit(x_train_flat, y_train, epochs=12, batch_size=128,
        validation_split=0.1, verbose=1)
ann_loss, ann_acc = ann.evaluate(x_test_flat, y_test, verbose=0)
ann.save(MODEL_DIR / "fashion_ann.keras")
ann_pred = ann.predict(x_test_flat, verbose=0).argmax(axis=1)

metrics = {
    "dataset": "Fashion-MNIST",
    "train_samples": int(len(x_train)),
    "test_samples": int(len(x_test)),
    "classes": LABELS,
    "baseline": {"name": "Linear SGD classifier", "accuracy": round(float(baseline_acc) * 100, 2)},
    "ann": {"name": "Dense ANN (256-128-10)", "accuracy": round(float(ann_acc) * 100, 2),
            "test_loss": round(float(ann_loss), 4)},
    "ann_classification_report": classification_report(
        y_test, ann_pred, target_names=LABELS, output_dict=True, zero_division=0
    )
}
(MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("\\nRESULTS")
print(f"Baseline accuracy: {baseline_acc*100:.2f}%")
print(f"Dense ANN accuracy: {ann_acc*100:.2f}%")
print("Saved model and metrics in models/")
