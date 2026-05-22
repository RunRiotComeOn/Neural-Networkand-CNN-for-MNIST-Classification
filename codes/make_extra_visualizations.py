import gzip
import json
import pickle
from pathlib import Path
from struct import unpack

import matplotlib.pyplot as plt
import numpy as np

import mynn as nn


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def read_mnist(images_path, labels_path):
    with gzip.open(images_path, "rb") as f:
        _, num, rows, cols = unpack(">4I", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)
    with gzip.open(labels_path, "rb") as f:
        _, num = unpack(">2I", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return images.astype(np.float32) / 255.0, labels


def evaluate_logits(model, X, batch_size=512):
    logits = []
    flat = X.reshape(X.shape[0], -1)
    for start in range(0, X.shape[0], batch_size):
        logits.append(model(flat[start:start + batch_size]))
    return np.vstack(logits)


def plot_misclassified_examples(model, X, y):
    logits = evaluate_logits(model, X)
    pred = np.argmax(logits, axis=1)
    wrong = np.where(pred != y)[0]
    confidence = nn.op.softmax(logits[wrong]).max(axis=1)
    chosen = wrong[np.argsort(-confidence)[:16]]

    fig, axes = plt.subplots(4, 4, figsize=(7, 7))
    for ax, idx in zip(axes.ravel(), chosen):
        ax.imshow(X[idx], cmap="gray")
        ax.set_title(f"true {y[idx]}, pred {pred[idx]}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Confident misclassified test examples", fontsize=13)
    fig.tight_layout()
    path = ARTIFACTS / "misclassified_examples.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_mlp_weights(path):
    with open(path, "rb") as f:
        state = pickle.load(f)
    first_layer = state[2]["W"]
    norms = np.linalg.norm(first_layer, axis=0)
    chosen = np.argsort(-norms)[:16]

    fig, axes = plt.subplots(4, 4, figsize=(7, 7))
    vmax = np.max(np.abs(first_layer[:, chosen]))
    for ax, idx in zip(axes.ravel(), chosen):
        ax.imshow(first_layer[:, idx].reshape(28, 28), cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(f"hidden {idx}", fontsize=9)
        ax.axis("off")
    fig.suptitle("MLP first-layer weights reshaped as images", fontsize=13)
    fig.tight_layout()
    out = ARTIFACTS / "mlp_weights.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_all_conv_kernels(path):
    model = nn.models.Model_CNN()
    model.load_model(path)
    conv_layers = [layer for layer in model.layers if isinstance(layer, nn.op.conv2D)]
    rows = len(conv_layers)
    cols = max(layer.W.shape[0] for layer in conv_layers)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, max(1.6, rows * 1.6)))
    axes = np.array(axes).reshape(rows, cols)
    for r, layer in enumerate(conv_layers):
        kernels = layer.W[:, 0]
        vmax = np.max(np.abs(kernels))
        for c in range(cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < kernels.shape[0]:
                ax.imshow(kernels[c], cmap="coolwarm", vmin=-vmax, vmax=vmax)
                ax.set_title(f"L{r + 1} K{c + 1}", fontsize=8)
    fig.suptitle("All learned convolution kernels", fontsize=13)
    fig.tight_layout()
    out = ARTIFACTS / "all_conv_kernels.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main():
    with open(ARTIFACTS / "results.json", "r", encoding="utf-8") as f:
        results = json.load(f)
    X_test, y_test = read_mnist(
        ROOT / "dataset" / "MNIST" / "t10k-images-idx3-ubyte.gz",
        ROOT / "dataset" / "MNIST" / "t10k-labels-idx1-ubyte.gz",
    )
    cnn = nn.models.Model_CNN()
    cnn.load_model(results["test_results"]["CNN-Momentum"]["path"])
    paths = {
        "misclassified_examples": str(plot_misclassified_examples(cnn, X_test, y_test)),
        "mlp_weights": str(plot_mlp_weights(results["test_results"]["MLP-SGD"]["path"])),
        "all_conv_kernels": str(plot_all_conv_kernels(results["test_results"]["CNN-Momentum"]["path"])),
    }
    results["figures"].update(paths)
    with open(ARTIFACTS / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
