import gzip
import json
import os
import pickle
from pathlib import Path
from struct import unpack

import matplotlib.pyplot as plt
import numpy as np

import mynn as nn


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODELS = ROOT / "trained_models"
ARTIFACTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)


def read_mnist(images_path, labels_path, flatten=True):
    with gzip.open(images_path, "rb") as f:
        _, num, rows, cols = unpack(">4I", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)
    with gzip.open(labels_path, "rb") as f:
        _, num = unpack(">2I", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    images = images.astype(np.float32) / 255.0
    if flatten:
        images = images.reshape(images.shape[0], -1)
    return images, labels


def batches(X, y, batch_size, rng):
    indices = rng.permutation(X.shape[0])
    for start in range(0, X.shape[0], batch_size):
        idx = indices[start:start + batch_size]
        yield X[idx], y[idx]


def evaluate(model, X, y, batch_size=512):
    logits_all = []
    losses = []
    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)
    for start in range(0, X.shape[0], batch_size):
        xb = X[start:start + batch_size]
        yb = y[start:start + batch_size]
        logits = model(xb)
        logits_all.append(logits)
        losses.append(loss_fn(logits, yb) * xb.shape[0])
    logits_all = np.vstack(logits_all)
    return {
        "accuracy": float(nn.metric.accuracy(logits_all, y)),
        "loss": float(np.sum(losses) / X.shape[0]),
        "logits": logits_all,
    }


def train_model(name, model, optimizer, train_set, valid_set, epochs=4, batch_size=128, scheduler=None):
    X_train, y_train = train_set
    X_valid, y_valid = valid_set
    rng = np.random.default_rng(23307110412)
    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)
    history = {"train_loss": [], "train_acc": [], "valid_loss": [], "valid_acc": []}
    best_acc = -1.0
    best_path = MODELS / f"{name}.pickle"

    for epoch in range(epochs):
        epoch_logits = []
        epoch_labels = []
        epoch_losses = []
        for xb, yb in batches(X_train, y_train, batch_size, rng):
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss_fn.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            epoch_logits.append(logits)
            epoch_labels.append(yb)
            epoch_losses.append(loss * xb.shape[0])

        train_logits = np.vstack(epoch_logits)
        train_labels = np.concatenate(epoch_labels)
        valid_eval = evaluate(model, X_valid, y_valid)
        train_loss = float(np.sum(epoch_losses) / X_train.shape[0])
        train_acc = float(nn.metric.accuracy(train_logits, train_labels))
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["valid_loss"].append(valid_eval["loss"])
        history["valid_acc"].append(valid_eval["accuracy"])
        print(
            f"{name} epoch {epoch + 1}/{epochs}: "
            f"train_acc={train_acc:.4f}, valid_acc={valid_eval['accuracy']:.4f}, "
            f"train_loss={train_loss:.4f}, valid_loss={valid_eval['loss']:.4f}"
        )
        if valid_eval["accuracy"] > best_acc:
            best_acc = valid_eval["accuracy"]
            model.save_model(best_path)

    return history, str(best_path)


def load_saved_model(path, model_type):
    if model_type == "cnn":
        model = nn.models.Model_CNN()
    else:
        model = nn.models.Model_MLP()
    model.load_model(path)
    return model


def confusion_matrix(pred, labels, n=10):
    matrix = np.zeros((n, n), dtype=int)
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
    path = ARTIFACTS / "learning_curves.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return str(path)


def plot_confusion(matrix):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    for i in range(10):
        for j in range(10):
            value = matrix[i, j]
            if value:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = ARTIFACTS / "confusion_matrix.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return str(path)


def plot_kernels(model):
    conv = next(layer for layer in model.layers if isinstance(layer, nn.op.conv2D))
    kernels = conv.W[:, 0]
    cols = min(8, kernels.shape[0])
    fig, axes = plt.subplots(1, cols, figsize=(cols * 1.4, 1.5))
    if cols == 1:
        axes = [axes]
    for ax, kernel in zip(axes, kernels[:cols]):
        ax.imshow(kernel, cmap="coolwarm")
        ax.axis("off")
    fig.tight_layout()
    path = ARTIFACTS / "conv_kernels.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return str(path)


def gaussian_robustness(model, X_test, y_test):
    rng = np.random.default_rng(10412)
    results = {}
    for sigma in [0.05, 0.10, 0.20]:
        noisy = np.clip(X_test + rng.normal(0, sigma, X_test.shape), 0, 1)
        results[str(sigma)] = evaluate(model, noisy, y_test)["accuracy"]
    return results


def main():
    np.random.seed(233071104)
    train_X, train_y = read_mnist(
        ROOT / "dataset" / "MNIST" / "train-images-idx3-ubyte.gz",
        ROOT / "dataset" / "MNIST" / "train-labels-idx1-ubyte.gz",
    )
    test_X, test_y = read_mnist(
        ROOT / "dataset" / "MNIST" / "t10k-images-idx3-ubyte.gz",
        ROOT / "dataset" / "MNIST" / "t10k-labels-idx1-ubyte.gz",
    )

    rng = np.random.default_rng(23307110412)
    order = rng.permutation(train_X.shape[0])
    valid_idx = order[:3000]
    train_idx = order[3000:18000]
    X_train, y_train = train_X[train_idx], train_y[train_idx]
    X_valid, y_valid = train_X[valid_idx], train_y[valid_idx]

    histories = {}
    paths = {}

    mlp = nn.models.Model_MLP([784, 256, 10], "ReLU", [1e-4, 1e-4])
    mlp_opt = nn.optimizer.SGD(init_lr=0.10, model=mlp)
    histories["MLP-SGD"], paths["MLP-SGD"] = train_model(
        "mlp_sgd", mlp, mlp_opt, (X_train, y_train), (X_valid, y_valid), epochs=5, batch_size=128
    )

    cnn = nn.models.Model_CNN(channels=8, hidden=64)
    cnn_opt = nn.optimizer.SGD(init_lr=0.08, model=cnn)
    histories["CNN-SGD"], paths["CNN-SGD"] = train_model(
        "cnn_sgd", cnn, cnn_opt, (X_train, y_train), (X_valid, y_valid), epochs=5, batch_size=128
    )

    cnn_m = nn.models.Model_CNN(channels=8, hidden=64)
    cnn_m_opt = nn.optimizer.MomentGD(init_lr=0.04, model=cnn_m, mu=0.9)
    cnn_m_sched = nn.lr_scheduler.MultiStepLR(cnn_m_opt, milestones=[350, 525], gamma=0.5)
    histories["CNN-Momentum"], paths["CNN-Momentum"] = train_model(
        "cnn_momentum", cnn_m, cnn_m_opt, (X_train, y_train), (X_valid, y_valid), epochs=5, batch_size=128, scheduler=cnn_m_sched
    )

    test_results = {}
    for name, path in paths.items():
        model_type = "cnn" if name.startswith("CNN") else "mlp"
        model = load_saved_model(path, model_type)
        test_eval = evaluate(model, test_X, test_y)
        test_results[name] = {
            "path": path,
            "test_accuracy": test_eval["accuracy"],
            "test_loss": test_eval["loss"],
        }
        if name == "CNN-Momentum":
            pred = np.argmax(test_eval["logits"], axis=1)
            matrix = confusion_matrix(pred, test_y)
            test_results[name]["robustness"] = gaussian_robustness(model, test_X, test_y)
            test_results[name]["confusion_matrix"] = matrix.tolist()
            plot_confusion(matrix)
            plot_kernels(model)

    figures = {
        "learning_curves": plot_learning(histories),
        "confusion_matrix": str(ARTIFACTS / "confusion_matrix.png"),
        "conv_kernels": str(ARTIFACTS / "conv_kernels.png"),
    }

    summary = {
        "student": {"name": "Yixu Huang", "student_no": "23307110412"},
        "split": {"train": int(X_train.shape[0]), "validation": int(X_valid.shape[0]), "test": int(test_X.shape[0])},
        "histories": histories,
        "test_results": test_results,
        "figures": figures,
    }
    with open(ARTIFACTS / "results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(test_results, indent=2))


if __name__ == "__main__":
    main()
