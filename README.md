# Deep Learning: Image Classification with MLPs and CNNs

Image-classification experiments using Python, TensorFlow, and Keras. This project explores multilayer perceptrons (MLPs) and convolutional neural networks (CNNs) across three benchmark datasets: MNIST, Fashion-MNIST, and CIFAR-10.

## Overview

The repository demonstrates a complete basic training workflow:

- Load datasets using Keras.
- Normalize image pixel values to the range [0, 1].
- Reshape inputs for fully connected or convolutional models.
- Convert class labels to one-hot representations.
- Build, train, and evaluate neural networks.

## Experiments and Results

Test accuracies below come from the saved notebook outputs; they have not been independently rerun.

| Dataset | Model | Optimizer | Epochs | Batch size | Test accuracy |
|---------|-------|-----------|--------|------------|---------------|
| MNIST | MLP | RMSprop | 5 | 128 | 98.12% |
| Fashion-MNIST | MLP | Adam | 5 | 128 | 87.13% |
| MNIST | CNN | Adam | 5 | 64 | 99.20% |
| Fashion-MNIST | CNN | Adam | 5 | 64 | 89.36% |
| CIFAR-10 | CNN | Adam | 10 | 64 | 70.09% |

The CNN achieved higher test accuracy than the MLP on both MNIST and Fashion-MNIST in these recorded runs. Training configurations differ, so these results are illustrative rather than a controlled architecture comparison.

## Datasets

| Dataset | Task | Image shape | Classes |
|---------|------|-------------|---------|
| MNIST | Handwritten digit classification | 28 × 28, grayscale | 10 |
| Fashion-MNIST | Clothing category classification | 28 × 28, grayscale | 10 |
| CIFAR-10 | Object classification | 32 × 32, RGB | 10 |

Datasets download automatically through `tensorflow.keras.datasets` on first use.

## Model Architectures

### Multilayer Perceptron

Used for MNIST and Fashion-MNIST:

- Flattened input: 784 pixel values
- Dense layer: 512 units, ReLU
- Dense layer: 256 units, ReLU
- Output layer: 10 units, softmax

### Convolutional Neural Network

Used for all three datasets:

- Conv2D: 32 filters, 3 × 3 kernel, ReLU
- MaxPooling2D: 2 × 2
- Conv2D: 64 filters, 3 × 3 kernel, ReLU
- MaxPooling2D: 2 × 2
- Conv2D: 64 filters, 3 × 3 kernel, ReLU
- Flatten
- Dense layer: 64 units, ReLU
- Output layer: 10 units, softmax

All models use categorical cross-entropy loss and accuracy as the evaluation metric. A 10% validation split is used in every experiment except the MNIST MLP.

## Repository Files

| File | Description |
|------|-------------|
| `IDL_Task1.ipynb` | Jupyter notebook containing all five experiments and saved training outputs |
| `IDL_Task1.py` | Python script containing the same five experiments |

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Praneeth-496/Deep-learning.git
cd Deep-learning
```

### 2. Install dependencies

Use a Python environment compatible with your TensorFlow installation.

```bash
python -m pip install tensorflow notebook
```

### 3. Run the experiments

Run all five experiments sequentially:

```bash
python IDL_Task1.py
```

Alternatively, open the notebook and run individual experiment cells:

```bash
jupyter notebook IDL_Task1.ipynb
```

Training progress and test accuracy are printed during execution.

## Limitations

- Results are from individual recorded runs; no fixed random seed is configured.
- Dependency versions are not pinned.
- The current code does not save trained models.
- Data augmentation, hyperparameter search, and deployment are not implemented.

## Potential Improvements

- Set random seeds and record dependency versions.
- Plot training and validation learning curves.
- Add confusion matrices and per-class evaluation.
- Explore data augmentation and regularization.
- Save trained models for later inference.

## Author

[Praneeth Dathu](https://github.com/Praneeth-496)
