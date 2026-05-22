import json
from pathlib import Path

import numpy as np

import mynn as nn
from run_project_experiments import ROOT, ARTIFACTS, evaluate, read_mnist, train_model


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

    model = nn.models.Model_CNN2(channels1=8, channels2=16, hidden=64)
    optimizer = nn.optimizer.MomentGD(init_lr=0.035, model=model, mu=0.9)
    scheduler = nn.lr_scheduler.MultiStepLR(optimizer, milestones=[350, 525], gamma=0.5)
    history, path = train_model(
        "cnn2_momentum",
        model,
        optimizer,
        (X_train, y_train),
        (X_valid, y_valid),
        epochs=5,
        batch_size=128,
        scheduler=scheduler,
    )

    saved = nn.models.Model_CNN2()
    saved.load_model(path)
    test_eval = evaluate(saved, test_X, test_y)
    result = {
        "model": "Model_CNN2",
        "architecture": "Conv(1->8, 3x3, stride=2) - ReLU - Conv(8->16, 3x3, stride=2) - ReLU - Linear(64) - ReLU - Linear(10)",
        "checkpoint": path,
        "history": history,
        "test_accuracy": test_eval["accuracy"],
        "test_loss": test_eval["loss"],
    }
    out = ARTIFACTS / "two_layer_cnn_results.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
