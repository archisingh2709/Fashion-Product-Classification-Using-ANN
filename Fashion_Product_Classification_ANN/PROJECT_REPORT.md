# Project Report: Fashion Product Classification Using ANN

## Aim
To classify Fashion-MNIST images into clothing categories using a dense Artificial Neural Network and compare its performance with a simple baseline.

## Problem statement
Manual categorization of fashion images can be automated using machine learning. The task is a 10-class image classification problem.

## Dataset and preprocessing
Fashion-MNIST contains 70,000 28×28 grayscale images and 10 labels. Pixel values are normalized from 0–255 to 0–1. Each image is flattened into 784 features for the dense ANN.

## Methodology
1. Load and split Fashion-MNIST into 60,000 training and 10,000 test samples.
2. Normalize pixel values.
3. Train a linear SGD classifier as the baseline.
4. Train a dense ANN with two ReLU hidden layers and dropout.
5. Evaluate both models on the same test set.
6. Save the trained ANN and evaluation metrics.
7. Use the FastAPI endpoint to predict the category of an uploaded image.

## Evaluation
Run `python train.py`. The script prints baseline and ANN test accuracy and writes the exact values to `models/metrics.json`. Report the measured values from that file in your final submission.

## Conclusion
The ANN learns nonlinear relationships between pixel inputs and clothing classes and is more expressive than a linear baseline. However, flattening discards the explicit 2D arrangement of pixels. CNNs are designed to exploit local spatial patterns through convolution and shared weights, so they are generally a stronger architecture for image tasks.
