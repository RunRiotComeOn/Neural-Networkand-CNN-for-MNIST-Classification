import gzip
import json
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


def evaluate(model, X, y, batch_size=512):
    logits = []
    flat = X.reshape(X.shape[0], -1)
    for start in range(0, X.shape[0], batch_size):
        logits.append(model(flat[start:start + batch_size]))
    logits = np.vstack(logits)
    return logits, float(nn.metric.accuracy(logits, y))


def confusion_matrix(pred, labels):
    matrix = np.zeros((10, 10), dtype=int)
    for truth, guess in zip(labels, pred):
        matrix[int(truth), int(guess)] += 1
    return matrix


def plot_learning(histories):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, hist in histories.items():
        xs = np.arange(1, len(hist["train_loss"]) + 1)
        axes[0].plot(xs, hist["train_loss"], marker="o", label=f"{name} train")
        axes[0].plot(xs, hist["valid_loss"], marker="s", linestyle="--", label=f"{name} valid")
        axes[1].plot(xs, hist["train_acc"], marker="o", label=f"{name} train")
        axes[1].plot(xs, hist["valid_acc"], marker="s", linestyle="--", label=f"{name} valid")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    out = ARTIFACTS / "learning_curves_cnn2.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_confusion(matrix):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    for i in range(10):
        for j in range(10):
            if matrix[i, j]:
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = ARTIFACTS / "confusion_matrix_cnn2.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_misclassified(model, X, y):
    logits, _ = evaluate(model, X, y)
    pred = np.argmax(logits, axis=1)
    wrong = np.where(pred != y)[0]
    confidence = nn.op.softmax(logits[wrong]).max(axis=1)
    chosen = wrong[np.argsort(-confidence)[:16]]
    fig, axes = plt.subplots(4, 4, figsize=(7, 7))
    for ax, idx in zip(axes.ravel(), chosen):
        ax.imshow(X[idx], cmap="gray")
        ax.set_title(f"true {y[idx]}, pred {pred[idx]}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Confident misclassified test examples: CNN2-Momentum", fontsize=13)
    fig.tight_layout()
    out = ARTIFACTS / "misclassified_examples_cnn2.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_conv_kernels(model):
    conv_layers = [layer for layer in model.layers if isinstance(layer, nn.op.conv2D)]
    cols = max(layer.W.shape[0] for layer in conv_layers)
    fig, axes = plt.subplots(len(conv_layers), cols, figsize=(cols * 1.0, len(conv_layers) * 1.4 + 0.5))
    axes = np.array(axes).reshape(len(conv_layers), cols)
    for r, layer in enumerate(conv_layers):
        kernels = layer.W.mean(axis=1)
        vmax = np.max(np.abs(kernels))
        for c in range(cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < kernels.shape[0]:
                ax.imshow(kernels[c], cmap="coolwarm", vmin=-vmax, vmax=vmax)
                ax.set_title(f"L{r + 1} K{c + 1}", fontsize=7)
    fig.suptitle("All CNN2 convolution filters, averaged over input channels", fontsize=13)
    fig.tight_layout()
    out = ARTIFACTS / "all_conv_kernels_cnn2.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main():
    with open(ARTIFACTS / "results.json", "r", encoding="utf-8") as f:
        base = json.load(f)
    cnn2_sgd = json.loads((ARTIFACTS / "two_layer_cnn_sgd_results.json").read_text(encoding="utf-8"))
    cnn2_m = json.loads((ARTIFACTS / "two_layer_cnn_results.json").read_text(encoding="utf-8"))
    cnn3_m = json.loads((ARTIFACTS / "three_layer_cnn_results.json").read_text(encoding="utf-8"))

    X_test, y_test = read_mnist(
        ROOT / "dataset" / "MNIST" / "t10k-images-idx3-ubyte.gz",
        ROOT / "dataset" / "MNIST" / "t10k-labels-idx1-ubyte.gz",
    )
    model = nn.models.Model_CNN2()
    model.load_model(cnn2_m["checkpoint"])
    logits, acc = evaluate(model, X_test, y_test)
    pred = np.argmax(logits, axis=1)
    matrix = confusion_matrix(pred, y_test)

    rng = np.random.default_rng(10412)
    robustness = {}
    for sigma in [0.05, 0.10, 0.20]:
        noisy = np.clip(X_test + rng.normal(0, sigma, X_test.shape), 0, 1)
        _, noisy_acc = evaluate(model, noisy, y_test)
        robustness[str(sigma)] = noisy_acc

    plot_learning({
        "MLP-SGD": base["histories"]["MLP-SGD"],
        "CNN2-SGD": cnn2_sgd["history"],
        "CNN2-Momentum": cnn2_m["history"],
    })
    plot_confusion(matrix)
    plot_misclassified(model, X_test, y_test)
    plot_conv_kernels(model)

    summary = {
        "MLP-SGD": {
            "valid_acc": base["histories"]["MLP-SGD"]["valid_acc"][-1],
            "test_acc": base["test_results"]["MLP-SGD"]["test_accuracy"],
            "test_loss": base["test_results"]["MLP-SGD"]["test_loss"],
        },
        "CNN2-SGD": {
            "valid_acc": cnn2_sgd["history"]["valid_acc"][-1],
            "test_acc": cnn2_sgd["test_accuracy"],
            "test_loss": cnn2_sgd["test_loss"],
        },
        "CNN2-Momentum": {
            "valid_acc": cnn2_m["history"]["valid_acc"][-1],
            "test_acc": cnn2_m["test_accuracy"],
            "test_loss": cnn2_m["test_loss"],
            "robustness": robustness,
        },
        "CNN3-Momentum": {
            "valid_acc": cnn3_m["history"]["valid_acc"][-1],
            "test_acc": cnn3_m["test_accuracy"],
            "test_loss": cnn3_m["test_loss"],
        },
    }
    (ARTIFACTS / "cnn2_main_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
