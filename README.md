<h1 align="center">
  <img src="images/readme/banner.png" width="100%" alt="Fourier Image Classification">
</h1>

<p align="center">
  <strong>Can a small CNN outperform ResNet18 and MobileNetV2 on 32 × 32 grayscale patterns?</strong>
</p>

<p align="center">
  <a href="uv.lock"><img src="images/readme/stack.svg" alt="Python 3.13 · TensorFlow 2.21 · Keras 3.16 · JupyterLab 4.6"></a>
</p>

<p align="center">
  <a href="#dataset">Dataset</a> ·
  <a href="#method">Method</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="#results">Results</a> ·
  <a href="#errors">Error analysis</a> ·
  <a href="#setup">Getting started</a>
</p>

## 📖 Overview

The task is to predict one of nine letter labels from a grayscale pattern. Across five experiments, the **custom CNN** reached **84.80% validation accuracy**, beating the next-best model, ResNet18, by 1.03 percentage points. It also processed images 4.44× as fast while using just 1.26% as many parameters.

| Images | Classes | Model configurations | CNN parameters | Holdout accuracy |
|:---:|:---:|:---:|:---:|:---:|
| 30,000 | 9 | 5 | 140,585 | **84.30%** |

**[📓 Read the experimental report](s4034066_project1_report.ipynb)** · **[⚡ Train the CNN](s4034066_project1_reduced_notebook.ipynb)**

<a name="dataset"></a>

## 🔬 Dataset

Many images have a bright centre surrounded by rings, streaks or both. The patterns resemble two-dimensional Fourier spectra. The classifier takes the supplied pixel values directly, without computing a Fourier transform.

![Three examples per class, with columns labelled a, b, c, d, e, f, g, h and k](images/readme/dataset_gallery.png)

*Look down column `a` to see how much one class can vary. Then compare the diagonal streaks in `f` and `k`, the two labels the CNN most often confused with each other.*

<details>
<summary><strong>Data format, class balance and duplicate checks</strong></summary>

[`student_dataset.npz`](student_dataset.npz) contains two arrays.

| Key | Shape | Contents |
|---|---|---|
| `images` | `(30000, 32, 32)` | Single-channel `float32` values in `[0, 1]` |
| `labels` | `(30000,)` | One of `a`, `b`, `c`, `d`, `e`, `f`, `g`, `h`, `k` |

All 30,000 pixel arrays are distinct. Class frequencies range from 10.22% for `e` to 11.64% for `g`. Visually similar examples can still have different labels.

![Class counts range from 3,066 images in e to 3,492 in g](images/readme/class_distribution.svg)

</details>

<a name="method"></a>

## ⚙️ Method

Two stratified splits with seed `42` preserve the class proportions across the **80% training, 10% validation and 10% holdout** sets. Only training images receive augmentation. Each run keeps the checkpoint with the lowest validation loss. The model comparison uses validation results, leaving the holdout for the selected CNN.

```mermaid
flowchart LR
    D["30,000 images"] --> T["Training<br/>24,000 images"]
    D --> V["Validation<br/>3,000 images"]
    D --> H["Holdout<br/>3,000 images"]
    T --> M["Augment and train<br/>five candidates"]
    M --> C["Select the<br/>custom CNN"]
    V --> C
    C --> E["Final evaluation"]
    H --> E
    style C fill:#12523f,stroke:#51e3ad,color:#ffffff
    style E fill:#153968,stroke:#6faaff,color:#ffffff
```

<details>
<summary><strong>See the four training augmentations on one image</strong></summary>

![One class g training sample and separate examples of rotation, contrast, brightness and Gaussian noise](images/readme/augmentation_examples.png)

The examples isolate each transformation. During training, Keras applies them in sequence with rotations up to ±5.4°, contrast factor `0.15`, brightness factor `0.10` and Gaussian noise with standard deviation `0.015`. The pipeline clips the result to `[0, 1]`.

</details>

<a name="experiments"></a>

## 🧪 Experiments

The experiments test whether a deeper residual network, a lightweight mobile architecture or ImageNet features can improve on a small CNN trained at the original resolution.

| Run | Model | Initialisation | Input to the backbone | What changes |
|:---:|---|---|:---:|---|
| E01 | Custom CNN | Scratch | 32 × 32 × 1 | Five convolutions with 32, 64 and 128 filters |
| E02 | ResNet18 | Scratch | 32 × 32 × 1 | Residual blocks with a stride-1 input convolution |
| E03 | MobileNetV2 | Scratch | 64 × 64 × 1 | Inverted residual blocks on resized images |
| E04 | ResNet18 | ImageNet | 224 × 224 × 3 | Standard ResNet stem and preset preprocessing |
| E05 | MobileNetV2 | ImageNet | 64 × 64 × 3 | Grayscale values repeated across three channels |

<details>
<summary><strong>🧠 Explore the three architectures trained from scratch</strong></summary>

| [Custom CNN](images/cnn_architecture.png) | [ResNet18](images/resnet18_architecture.png) | [MobileNetV2](images/mobilenetv2_architecture.png) |
|:---:|:---:|:---:|
| ![Five convolutions and global average pooling](images/cnn_architecture.png) | ![Four stages of residual blocks](images/resnet18_architecture.png) | ![MobileNetV2 backbone and classification head](images/mobilenetv2_architecture.png) |

The custom CNN uses two pairs of 3 × 3 convolutions, each pair followed by max pooling. A final 128-filter convolution produces an 8 × 8 feature map. Global average pooling reduces this to 128 features before 20% dropout and a linear layer with nine outputs.

</details>

### Training and checkpoint selection

All five runs used AdamW, weight decay of `1e-4`, sparse categorical cross-entropy and batches of 128 images.

| Training stage | Epoch budget | Initial learning rate |
|---|---:|---:|
| Train from scratch | 60 | `3e-4` |
| Train the new head on a frozen ImageNet backbone | 20 | `1e-3` |
| Fine-tune the backbone with batch normalisation frozen | 40 | `1e-5` |

![Validation accuracy and loss over time. ResNet18 learns quickly, while the custom CNN reaches the lowest validation loss near the end of training.](images/readme/learning_curves.svg)

ResNet18 reached its lowest validation loss at epoch 14. The custom CNN kept improving until epoch 59. Its accuracy rose again in epoch 60, but loss increased from **0.4190** to **0.4219**, so epoch 59 remained the selected checkpoint.

<details>
<summary><strong>Compare training and validation curves for each run</strong></summary>

![Training and validation accuracy and loss for all candidates, with selected epochs 59, 14, 22, 59 and 52 in run order](images/readme/training_by_model.svg)

After five epochs without a lower validation loss, the scheduler halved the learning rate. Early stopping used a patience of ten epochs. ResNet18 and MobileNetV2 trained from scratch stopped after 24 and 32 epochs, respectively.

</details>

<a name="results"></a>

## 🏆 Results

### Validation leaderboard

| Model | Parameters | Accuracy ↑ | Loss ↓ | Images/s ↑ |
|---|---:|---:|---:|---:|
| 🥇 **Custom CNN** | **140,585** | **84.80%** | **0.4190** | **20,838** |
| ResNet18 | 11,181,897 | 83.77% | 0.4712 | 4,691 |
| MobileNetV2 | 2,268,937 | 81.77% | 0.5255 | 10,884 |
| ResNet18 · ImageNet | 11,190,729 | 81.13% | 0.5133 | 382 |
| MobileNetV2 · ImageNet | 2,269,513 | 80.13% | 0.5780 | 10,774 |

![The custom CNN sits at the top left of the accuracy versus parameter count chart, ahead of the four larger models](images/readme/accuracy_vs_parameters.svg)

> [!NOTE]
> The table uses the reloaded checkpoints evaluated on the same 3,000 validation images. The curves use the training logs. For the CNN, the log records 84.77% at epoch 59 and the reloaded model scores 84.80%, one more correct prediction.

<details>
<summary><strong>How fast was inference?</strong></summary>

![The CNN processes 20,838 validation images per second, followed by MobileNetV2 at 10,884](images/readme/inference_throughput.svg)

The CNN processed **4.44×** as many images per second as the scratch ResNet18. Each model completed three warm-up passes and ten timed passes over the full validation set with batches of 128. Throughput uses the median elapsed time, including the input pipeline and output collection. The report records a Tesla T4 GPU and TensorFlow 2.21.0. Timing varies with hardware and runtime conditions.

</details>

<details>
<summary><strong>Did ImageNet pretraining help?</strong></summary>

![Training from scratch led by 2.64 percentage points for ResNet18 and 1.64 points for MobileNetV2](images/readme/transfer_learning.svg)

Both ImageNet models improved during fine-tuning and finished behind their scratch counterparts. The input channels changed in both comparisons. ResNet18 also changed its input resolution and first layers. These runs cannot isolate the effect of pretrained weights alone.

</details>

### Final holdout evaluation

The selected CNN correctly classified **2,529 of 3,000** images reserved before training. The macro averages give each of the nine classes equal weight.

| Accuracy | Macro precision | Macro recall | Macro F1 |
|:---:|:---:|:---:|:---:|
| **84.30%** | **85.54%** | **84.31%** | **84.61%** |

<a name="errors"></a>

## 🔍 Error analysis

**The CNN labelled one in six `k` images as `f`.** It made this mistake 56 times, compared with 21 errors in the opposite direction. The gallery shows six examples of each, with the true label on the left of each arrow.

![Six k images classified as f and six f images classified as k from the holdout set](images/readme/misclassifications.png)

The CNN also predicted `f` for 25 images labelled `g` and 20 labelled `e`. That helps explain why `f` had **86.19% recall** but only **61.85% precision**. Visual similarity alone cannot establish whether any of these labels are incorrect.

<details>
<summary><strong>Inspect the confusion matrix and per-class scores</strong></summary>

![Confusion matrix with actual classes in rows and predicted classes in columns. The largest off-diagonal count is 56 in row k, column f.](images/readme/confusion_matrix.svg)

![Class a has the highest F1 at 91.27%. Class f has the lowest at 72.02%, and k has the lowest recall at 73.81%.](images/readme/class_performance.svg)

</details>

<a name="setup"></a>

## 🚀 Getting started

**Just exploring?** Open the [report notebook](s4034066_project1_report.ipynb) to view the saved results and figures without training any models.

### 1. Set up the environment

Use Git and [uv](https://docs.astral.sh/uv/). The repository includes the dataset, [Python 3.13 project settings](pyproject.toml) and a [dependency lockfile](uv.lock).

```bash
git clone https://github.com/khangronky/fourier-image-classification.git
cd fourier-image-classification
uv sync --locked
uv run --locked jupyter lab
```

Keep the notebook working directory at the repository root. The badges show the locked environment. The report lists earlier versions of Keras and KerasHub, so a new run may produce slightly different scores.

### 2. Train the CNN and make predictions

Open the [reduced notebook](s4034066_project1_reduced_notebook.ipynb) and run **Define and Train**. This first code cell creates the data splits, trains the CNN and saves the best checkpoint to `artifacts/models/custom_cnn_best.keras`.

Run this example in a new cell immediately after training.

```python
predicted = predict_fn(X_holdout)
expected = CLASS_NAMES[y_holdout]

print("Predicted", predicted[:5])
print("Expected ", expected[:5])
print(f"Holdout accuracy {np.mean(predicted == expected):.2%}")
```

`predict_fn` accepts a batch of shape `(N, 32, 32)` with `float32` values in `[0, 1]` and returns one letter per image.

> [!IMPORTANT]
> The reduced notebook has two independent entry points. **Load the Saved Model** expects a separately supplied `s4034066_project1_model.keras` in the repository root. **Predict and Evaluate** expects the private `instructor_dataset.npz`. Neither file is included in a fresh clone. The example above uses the local holdout and needs only the first code cell.

### 3. Reproduce all five experiments

Open the [full report](s4034066_project1_report.ipynb). Before running it, create the output directories in a notebook cell.

```python
from pathlib import Path

for folder in ("artifacts/models", "artifacts/history"):
    Path(folder).mkdir(parents=True, exist_ok=True)
```

Run the report cells in order. The ImageNet models download weights on first use. Section VI trains and compares the candidates. Section VII loads `artifacts/models/cnn_best.keras` for holdout evaluation. Rerunning training can overwrite earlier checkpoints and CSV logs.

<details>
<summary><strong>📂 Project structure</strong></summary>

```text
.
├── s4034066_project1_report.ipynb            # All five experiments and saved outputs
├── s4034066_project1_reduced_notebook.ipynb  # Final CNN, loading and prediction
├── student_dataset.npz                       # Labelled images
├── pyproject.toml                            # Python and dependency requirements
├── uv.lock                                   # Resolved package versions
├── images/
│   ├── *_architecture.png                    # Model diagrams
│   └── readme/                               # Banner, galleries and charts
└── artifacts/                                # Local training outputs, ignored by Git
    ├── history/                              # Per-epoch CSV logs
    └── models/                               # Keras checkpoints
```

</details>

## 💡 What to test next

The compact CNN led on this split. A single run per configuration leaves open how stable the rankings are and which training choices mattered most.

- [ ] Repeat all five runs across multiple seeds and report the spread in validation accuracy.
- [ ] Compare the full augmentation pipeline with no augmentation and with each transformation removed in turn.
- [ ] Give each architecture the same tuning budget for learning rate and regularisation.
- [ ] Review the `k` and `f` errors alongside correctly classified examples to identify shared visual features.

## 📚 References and acknowledgements

**Nguyen Gia Khang** · COSC3068 Deep Learning · Project 1

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) · [KerasHub ResNet backbone](https://keras.io/keras_hub/api/models/resnet/resnet_backbone/)
- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381) · [Keras MobileNetV2](https://keras.io/api/applications/mobilenet/mobilenet_models/#mobilenetv2-function)
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) · [Full bibliography and AI disclosure](s4034066_project1_report.ipynb)

The banner is an AI-generated illustration inspired by the dataset. The galleries use project images, and the charts use the experiment logs, checkpoint evaluations and holdout predictions.
