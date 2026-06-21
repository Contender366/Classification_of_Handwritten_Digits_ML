# MNIST Machine Learning Model Comparison

## Overview

This project compares multiple machine learning classification algorithms on the **MNIST handwritten digit dataset**.

The goal is to train, tune, and evaluate several models using:
- Hyperparameter optimization with `GridSearchCV`
- Appropriate feature preprocessing
- Cross-validation
- Test-set evaluation
- Model ranking based on accuracy

The following models are evaluated:

- K-Nearest Neighbors (KNN)
- Decision Tree
- Logistic Regression
- Random Forest
- Gaussian Naive Bayes


---

## Dataset

The project uses the MNIST dataset provided by TensorFlow.

Each sample is:

- A grayscale image of size `28 × 28`
- Flattened into `784` numerical features
- A label from `0` to `9`

Example:
