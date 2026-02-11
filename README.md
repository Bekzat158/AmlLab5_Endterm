# Lab 5 – Backpropagation and Gradient Descent

> Advanced Machine Learning — Laboratory Work #5

## 📋 Overview

This lab focuses on understanding how neural networks learn through **gradient descent** and **backpropagation**. The notebook covers:

| Part | Topic | Description |
|------|-------|-------------|
| 1 | Gradient Descent Fundamentals | Manual implementation for linear regression |
| 2 | Loss Surface Visualization | Contour plots with GD trajectory |
| 3 | Backpropagation (Neural Network) | MNIST classification with `tf.GradientTape` |
| 4 | Optimizer Comparison | SGD vs Adam side-by-side |
| 5 | Theoretical Questions | Learning rate, vanishing gradients, etc. |

## 🛠 Tech Stack

- **Python 3.12**
- **NumPy** — manual gradient computation
- **Matplotlib** — visualization
- **TensorFlow / Keras** — neural network training
- **Jupyter** — interactive notebook

## 🚀 Getting Started

### Prerequisites

Make sure you have [`uv`](https://docs.astral.sh/uv/) installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Install Dependencies

```bash
uv sync
```

### Run the Notebook

```bash
uv run jupyter notebook lab5_backpropagation.ipynb
```

Or using Jupyter Lab:

```bash
uv run jupyter lab
```

## 📁 Project Structure

```
lab5_Endterm/
├── lab5_backpropagation.ipynb   # Main notebook (all tasks)
├── template_report.typ          # Typst report template
├── report.typ                   # Lab 5 report (Typst)
├── pyproject.toml               # Project config & dependencies
├── uv.lock                      # Lock file
└── README.md
```

## 📝 Report

The report is written in [Typst](https://typst.app/). To compile:

```bash
typst compile report.typ report.pdf
```

## 👤 Author

**Bekzat Sundetkhan**

---

*Astana IT University — Advanced Machine Learning, 2025*
