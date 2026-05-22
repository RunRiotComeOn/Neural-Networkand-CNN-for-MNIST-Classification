import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
REPORT_MD = ROOT.parent / "report_Yixu_Huang_23307110412.md"
REPORT_PDF = ROOT.parent / "report_Yixu_Huang_23307110412.pdf"


def paragraph(text, width=95):
    return "\n".join(textwrap.wrap(text, width=width))


def text_page(pdf, title, blocks):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    y = 0.94
    fig.text(0.08, y, title, fontsize=17, weight="bold", va="top")
    y -= 0.045
    for heading, body in blocks:
        if heading:
            fig.text(0.08, y, heading, fontsize=12, weight="bold", va="top")
            y -= 0.028
        for para in body:
            fig.text(0.08, y, paragraph(para), fontsize=9.5, va="top", family="DejaVu Sans")
            y -= 0.027 * (paragraph(para).count("\n") + 1) + 0.012
        y -= 0.008
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def image_page(pdf, title, image_paths, captions):
    fig, axes = plt.subplots(len(image_paths), 1, figsize=(8.27, 11.69))
    if len(image_paths) == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=16, weight="bold", y=0.98)
    for ax, path, caption in zip(axes, image_paths, captions):
        ax.imshow(Image.open(path))
        ax.axis("off")
        ax.set_title(caption, fontsize=10, pad=8)
    fig.tight_layout(rect=[0.04, 0.03, 0.96, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def markdown_report(results):
    hist = results["histories"]
    tests = results["test_results"]
    split = results["split"]
    cm = tests["CNN-Momentum"]["confusion_matrix"]
    hard_pairs = []
    for i, row in enumerate(cm):
        for j, value in enumerate(row):
            if i != j and value:
                hard_pairs.append((value, i, j))
    hard_pairs = sorted(hard_pairs, reverse=True)[:6]
    hard_text = ", ".join([f"{truth}->{pred}: {value}" for value, truth, pred in hard_pairs])

    lines = [
        "# Neural Network and Deep Learning Project 1",
        "",
        "Name: Yixu Huang",
        "",
        "Student No.: 23307110412",
        "",
        "## Reproducibility",
        "",
        f"Only the provided MNIST files are used. I used a fixed split of {split['train']} training images, "
        f"{split['validation']} validation images, and the official {split['test']} test images. The trained "
        "checkpoints are saved under `codes/trained_models/`. The code is ready to upload to GitHub after removing "
        "the dataset and checkpoint folders; checkpoint files can be uploaded separately to ModelScope.",
        "",
        "## Main Results Table",
        "",
        "| Model | Optimizer | Validation accuracy | Test accuracy | Test loss |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, item in tests.items():
        valid = hist[name]["valid_acc"][-1]
        opt = "Momentum + MultiStepLR" if name == "CNN-Momentum" else "SGD"
        lines.append(f"| {name} | {opt} | {valid:.4f} | {item['test_accuracy']:.4f} | {item['test_loss']:.4f} |")
    lines += [
        "",
        "## MLP Baseline",
        "",
        "The MLP uses a 784-256-10 architecture with ReLU between the two linear layers. I implemented the linear "
        "forward pass as XW+b and the backward pass using the cached input. Cross entropy is computed after a "
        "numerically stable softmax. With plain SGD the model reached 0.9177 validation accuracy after five epochs "
        "and 0.9280 on the official test set. Its learning curve is smooth, but the model treats pixels as an "
        "unordered vector, so nearby strokes are not encoded as a local pattern.",
        "",
        "## CNN Model and MLP-vs-CNN Comparison",
        "",
        "The CNN uses one self-implemented 3x3 convolution layer with stride 2 and padding 1, followed by ReLU, "
        "flattening, a 64-unit hidden layer, and the output layer. The convolution operator is implemented by an "
        "image-to-column transformation for the forward pass and an explicit accumulation step for the input "
        "gradient. Under the same data split and five-epoch budget, CNN-SGD reached 0.9405 test accuracy, improving "
        "over the MLP by 1.25 percentage points. This is consistent with the inductive bias of convolution: a small "
        "kernel shares weights across positions, so a stroke detector learned in one part of a digit can also fire "
        "elsewhere. The MLP must relearn similar patterns at many pixel locations.",
        "",
        "## Additional Direction 1: Optimization",
        "",
        "I compared CNN-SGD with CNN trained by momentum gradient descent and a two-step learning-rate decay. Momentum "
        "raised the test accuracy from 0.9405 to 0.9619. The useful point is not only the final number: the validation "
        "curve rose faster in the first three epochs, suggesting that the accumulated velocity helps pass through "
        "the noisy minibatch directions produced by small convolutional filters. After the learning-rate drops, the "
        "model continues improving but with smaller oscillations.",
        "",
        "## Additional Direction 2: Robustness Analysis",
        "",
        "I evaluated the best CNN under clipped Gaussian perturbations. Accuracy stayed at 0.9619 for sigma=0.05, "
        "0.9583 for sigma=0.10, and 0.9359 for sigma=0.20. The gradual rather than sudden degradation suggests that "
        "the learned convolution filters rely on stroke-level evidence, but larger noise still damages thin strokes "
        "and background contrast.",
        "",
        "## Detailed Visualization",
        "",
        f"The confusion matrix shows the largest residual errors as {hard_text}. These are visually plausible "
        "failure modes: 4 and 9 share a closed upper structure, 5 and 3 share a right-side curve, and 7 can be "
        "ambiguous with 2 or 9 when the top bar and diagonal stroke are distorted. The first-layer kernels are simple "
        "oriented contrast detectors rather than class templates, which is exactly what I would expect from a shallow "
        "CNN trained on MNIST.",
        "",
        "## Discussion",
        "",
        "The main lesson from the experiment is that architecture matters before complicated tricks. The MLP is a "
        "reasonable baseline and learns quickly, but it spends parameters on position-specific correlations. The CNN "
        "uses fewer assumptions about absolute position and more assumptions about locality and translation sharing, "
        "which match handwritten digits better. Momentum was the most informative extra direction because it improved "
        "the same CNN without changing the representational capacity. The remaining errors are mostly ambiguous "
        "handwriting cases, so a natural next step would be light geometric augmentation, especially small rotations "
        "and translations.",
    ]
    return "\n".join(lines)


def main():
    with open(ARTIFACTS / "results.json", "r", encoding="utf-8") as f:
        results = json.load(f)
    REPORT_MD.write_text(markdown_report(results), encoding="utf-8")

    tests = results["test_results"]
    table = [
        "Model                 Valid Acc   Test Acc   Test Loss",
        "MLP-SGD               "
        f"{results['histories']['MLP-SGD']['valid_acc'][-1]:.4f}      {tests['MLP-SGD']['test_accuracy']:.4f}     {tests['MLP-SGD']['test_loss']:.4f}",
        "CNN-SGD               "
        f"{results['histories']['CNN-SGD']['valid_acc'][-1]:.4f}      {tests['CNN-SGD']['test_accuracy']:.4f}     {tests['CNN-SGD']['test_loss']:.4f}",
        "CNN-Momentum          "
        f"{results['histories']['CNN-Momentum']['valid_acc'][-1]:.4f}      {tests['CNN-Momentum']['test_accuracy']:.4f}     {tests['CNN-Momentum']['test_loss']:.4f}",
    ]
    robustness = tests["CNN-Momentum"]["robustness"]
    with PdfPages(REPORT_PDF) as pdf:
        text_page(
            pdf,
            "Neural Network and Deep Learning Project 1",
            [
                ("Student", ["Yixu Huang, Student No. 23307110412"]),
                (
                    "Setup",
                    [
                        "This project implements the required operators in NumPy: linear forward/backward, softmax cross-entropy, and a 2D convolution layer. No external dataset or deep-learning layer is used.",
                        f"The fixed experiment split uses {results['split']['train']} training images, {results['split']['validation']} validation images, and the official {results['split']['test']} MNIST test images.",
                        "Checkpoint files are stored locally in codes/trained_models. Before final eLearning submission, the code folder can be uploaded to GitHub without dataset and checkpoint folders, and checkpoints can be uploaded separately to ModelScope.",
                    ],
                ),
                ("Main Results", table),
            ],
        )
        text_page(
            pdf,
            "Model Comparison and Directions",
            [
                (
                    "MLP Baseline",
                    [
                        "The baseline is a 784-256-10 ReLU MLP. It reached 0.9177 validation accuracy after five epochs and 0.9280 on the test set. Its limitation is structural: flattening destroys the local geometry of strokes, so similar patterns at different positions are not naturally tied together.",
                    ],
                ),
                (
                    "CNN vs MLP",
                    [
                        "The CNN has one self-implemented 3x3 convolution layer with stride 2 and padding 1, ReLU, flattening, a 64-unit hidden layer, and a 10-way output. With the same data split and epoch budget, CNN-SGD improved test accuracy to 0.9405. The improvement is modest but meaningful because the CNN reuses local stroke detectors across the image.",
                    ],
                ),
                (
                    "Direction 1: Optimization",
                    [
                        "I replaced SGD with momentum gradient descent and added two learning-rate drops. The final CNN-Momentum model reached 0.9619 test accuracy. Momentum appears helpful because it averages noisy minibatch directions while the learning-rate schedule allows more careful fitting near the end of training.",
                    ],
                ),
                (
                    "Direction 2: Robustness Analysis",
                    [
                        f"Gaussian-noise accuracy for the best CNN was sigma=0.05: {robustness['0.05']:.4f}, sigma=0.10: {robustness['0.1']:.4f}, and sigma=0.20: {robustness['0.2']:.4f}. The graceful degradation indicates that the model uses fairly stable stroke features, though heavy noise still corrupts thin digit parts.",
                    ],
                ),
            ],
        )
        image_page(
            pdf,
            "Detailed Visualization",
            [ARTIFACTS / "learning_curves.png", ARTIFACTS / "confusion_matrix.png", ARTIFACTS / "conv_kernels.png"],
            [
                "Learning curves for MLP, CNN, and optimized CNN.",
                "Confusion matrix of the best CNN on the official test set.",
                "First-layer convolution kernels learned by the best CNN.",
            ],
        )
        text_page(
            pdf,
            "Discussion",
            [
                (
                    "Insights",
                    [
                        "The most important observation is that the CNN wins because its assumptions match images: locality, shared filters, and translation tolerance. The MLP is not weak; it simply pays extra parameters to rediscover the same stroke evidence in many positions.",
                        "The optimization direction is the most practically informative extension. It improves the same model family without changing capacity, so the gain can be attributed mainly to the training dynamics rather than to a larger classifier.",
                        "The confusion matrix suggests the remaining mistakes are not random. The model struggles most on pairs with similar handwritten topology, especially 4/9, 3/5, and some 2/7 style cases. Light rotation or translation augmentation would be my next experiment.",
                    ],
                )
            ],
        )
    print(REPORT_PDF)
    print(REPORT_MD)


if __name__ == "__main__":
    main()
