# Neural Network and CNN for MNIST Classification

This repository contains a NumPy implementation for MNIST handwritten digit classification. It was completed for the Neural Network and Deep Learning course project.

## What Is Implemented

- Linear layer forward and backward propagation
- Softmax cross-entropy loss
- 2D convolution forward and backward propagation
- MLP baseline
- One-layer, two-layer, and three-layer CNN variants
- SGD, momentum gradient descent, and multi-step learning-rate scheduling
- Evaluation scripts and visualization utilities

The main reported model is a two-convolution-layer CNN:

```text
Conv(1 -> 8, 3x3, stride=2, padding=1)
ReLU
Conv(8 -> 16, 3x3, stride=2, padding=1)
ReLU
Flatten
Linear(64)
ReLU
Linear(10)
```

## Results

Using the fixed split in the experiment scripts:

| Model | Validation Accuracy | Test Accuracy |
|---|---:|---:|
| MLP + SGD | 91.77% | 92.80% |
| Two-layer CNN + SGD | 93.90% | 94.13% |
| Two-layer CNN + Momentum | 96.70% | 96.90% |

An additional depth comparison showed that a three-convolution-layer CNN did not improve test accuracy over the two-layer CNN under the same five-epoch setting.

## How To Run

Place the MNIST gzip files under:

```text
codes/dataset/MNIST/
```

Then run:

```bash
cd codes
python run_project_experiments.py
python train_two_layer_cnn_sgd.py
python train_two_layer_cnn.py
python train_three_layer_cnn.py
python make_cnn2_report_assets.py
python test_model.py
```

`test_model.py` evaluates the saved two-layer CNN checkpoint if it exists.

## Repository Hygiene

The dataset, generated figures, trained checkpoints, LaTeX report files, and compiled PDFs are intentionally ignored by git. This keeps the repository lightweight and avoids uploading large or submission-specific files.

