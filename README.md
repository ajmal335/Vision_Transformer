# Vision Transformer (ViT) — CIFAR-10

A professional Computer Vision project implementing a **Vision Transformer (ViT)** for image classification using the CIFAR-10 dataset.

This project demonstrates two approaches:

1. Building a Vision Transformer from scratch using PyTorch.
2. Using a pretrained Google ViT model with transfer learning.

The project is part of my **AI Engineer learning roadmap — Phase 7: Transformers for Vision**.

---

## Project Overview

Traditional Convolutional Neural Networks (CNNs) process images using convolutional filters.

Vision Transformers take a different approach.

The image is divided into small patches, and these patches are treated similarly to tokens in Natural Language Processing.

The basic pipeline is:

```text
Image
  ↓
Patch Embedding
  ↓
Transformer Encoder
  ↓
Classification Head
  ↓
Prediction
```

In this project, CIFAR-10 images are resized from **32×32 to 224×224** so they can be processed by the standard ViT architecture.

---

## Dataset

This project uses the **CIFAR-10** dataset.

CIFAR-10 contains:

* 50,000 training images
* 10,000 test images
* 10 classes
* RGB images
* Original image size: 32×32

### Classes

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

The dataset is downloaded automatically by the PyTorch dataset loader.

---

## Project Structure

```text
Vision_Transformer/
│
├── data/
│   └── CIFAR-10 dataset
│
├── models/
│   └── trained model checkpoints
│
├── config.py
├── dataset.py
├── model.py
├── pretrained_model.py
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
├── README.md
└── .gitignore
```

The dataset and trained model checkpoints are excluded from Git using `.gitignore`.

---

# Part 1 — Vision Transformer From Scratch

The first part of the project implements the major components of a Vision Transformer using PyTorch.

## Architecture

```text
Input Image
     ↓
Patch Embedding
     ↓
Position Embedding
     ↓
Transformer Encoder
     ↓
Classification Head
     ↓
10 CIFAR-10 Classes
```

---

## Patch Embedding

The image is divided into fixed-size patches.

For example:

```text
224 × 224 image
       ↓
16 × 16 patches
       ↓
14 × 14 = 196 patches
```

Each patch is converted into a vector representation.

These vectors become the input tokens for the Transformer.

---

## Transformer Encoder

The Transformer encoder contains:

* Multi-Head Self-Attention
* Layer Normalization
* Feed Forward Network
* Residual Connections

The encoder allows the model to learn relationships between different image patches.

---

## Training

The custom Vision Transformer was trained on CIFAR-10.

Training was performed using PyTorch.

Because the project was initially developed on CPU, training was relatively slow compared with GPU training.

---

# Part 2 — Pretrained Vision Transformer

The second part uses a pretrained Vision Transformer:

```text
google/vit-base-patch16-224
```

The model was pretrained on ImageNet.

Instead of training the complete Transformer from scratch, the pretrained Transformer is used as a feature extractor.

---

## Transfer Learning Architecture

```text
CIFAR-10 Image
      ↓
Resize to 224×224
      ↓
Pretrained ViT
      ↓
Frozen Transformer
      ↓
New Classification Head
      ↓
10 CIFAR-10 Classes
```

The original ImageNet classifier contains **1,000 classes**.

It is replaced with a new classifier containing **10 outputs** for CIFAR-10.

---

## Frozen Transfer Learning

For the pretrained experiment:

```text
Total parameters:      85,806,346
Trainable parameters:      7,690
Frozen parameters:     85,798,656
```

The pretrained Transformer parameters remain frozen while the new classification head is trained.

---

# Results

The pretrained Vision Transformer achieved the following result after the first training epoch:

```text
Train Accuracy     : 90.69%
Validation Accuracy: 92.94%
Validation Loss    : 0.2208
```

The best model was saved as:

```text
models/best_pretrained_vit.pth
```

The model checkpoint is intentionally excluded from GitHub using `.gitignore`.

---

# Technologies

* Python
* PyTorch
* Torchvision
* Transformers
* Hugging Face
* NumPy
* Pillow
* CIFAR-10

---

# Key Concepts Learned

This project covers:

* Vision Transformers
* Patch Embedding
* Image Patches
* Positional Embeddings
* Transformer Encoders
* Self-Attention
* Multi-Head Attention
* Residual Connections
* Layer Normalization
* Feed Forward Networks
* Classification Tokens
* Transfer Learning
* Frozen Layers
* Pretrained Models
* Fine-tuning concepts
* Model Evaluation

---

# Running the Project

## 1. Clone the repository

```bash
git clone https://github.com/ajmal335/Vision_Transformer.git
cd Vision_Transformer
```

## 2. Create the environment

```bash
conda create -n ai-engineer python=3.11
conda activate ai-engineer
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Download CIFAR-10

The dataset will be downloaded automatically when running the dataset code.

```bash
python dataset.py
```

## 5. Test the custom Vision Transformer

```bash
python model.py
```

## 6. Test the pretrained Vision Transformer

```bash
python pretrained_model.py
```

## 7. Train

```bash
python train.py
```

## 8. Evaluate

```bash
python evaluate.py
```

## 9. Run predictions

```bash
python predict.py
```

---

# Hardware

The project was developed and tested locally on macOS.

CPU training of Vision Transformers can be slow because the Transformer requires significant computation even when most parameters are frozen.

For longer training and fine-tuning experiments, a GPU environment such as **Google Colab** is recommended.

---

# Future Improvements

Possible future improvements include:

* Full ViT fine-tuning
* Learning-rate optimization
* Data augmentation
* Mixed precision training
* GPU training
* Confusion matrix
* Per-class precision and recall
* Prediction visualization
* TensorBoard experiment tracking
* Experiment comparison between CNN and ViT

---

# Learning Roadmap

This project is part of my AI Engineer roadmap.

### Previous Phases

* Python
* Data Analytics
* Machine Learning
* Deep Learning
* Professional PyTorch Project
* Computer Vision

### Current Phase

**Transformers for Vision**

### Future Phases

* Natural Language Processing
* Large Language Models
* Retrieval-Augmented Generation
* AI Agents
* Deployment
* MLOps

---

# Author

**Ajmal**

Aspiring AI Engineer

Focused on:

* Machine Learning
* Deep Learning
* Computer Vision
* Transformers
* Large Language Models
* RAG
* AI Engineering
