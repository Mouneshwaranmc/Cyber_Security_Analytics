# Cyber Security Threat & Network Traffic Prediction

## Project Overview

This project applies Machine Learning techniques to
identify cybersecurity threats and predict network
traffic volume.

Support Vector Machine (SVM) algorithms are used for
both classification and regression to analyze network
traffic patterns and evaluate model performance.

## Project Objectives

- Identify normal and attack network traffic.
- Predict network traffic volume.
- Analyze network traffic patterns.
- Compare different SVM kernels.
- Evaluate classification and regression models.

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset Description

The cybersecurity dataset contains network traffic
features used to identify potential security threats
and predict traffic volume.

Key features include:

- Network Protocol
- Source Packets
- Destination Packets
- Network Traffic Characteristics
- Attack and Normal Labels

## Machine Learning Workflow

1. Dataset Loading
2. Data Understanding
3. Data Cleaning
4. Categorical Data Encoding
5. Exploratory Data Analysis (EDA)
6. Data Visualization
7. Feature and Target Selection
8. Train-Test Split
9. Feature Scaling
10. Pipeline Creation
11. Model Training
12. Prediction
13. Model Evaluation

## Support Vector Classification (SVC)

The classification model identifies network traffic
as normal or attack.

### Target Classes

- Normal
- Attack

### Kernels Used

- Linear Kernel
- Polynomial Kernel
- Radial Basis Function (RBF) Kernel

### Evaluation Metrics

- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1-Score
- Classification Report

## Support Vector Regression (SVR)

The regression model predicts network traffic volume
based on network-related input features.

### Kernels Used

- Linear Kernel
- Polynomial Kernel
- RBF Kernel

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R2 Score

## Hyperparameters

- C: Regularization parameter
- Gamma: Influence of individual training samples
- Degree: Degree of the polynomial kernel
- Epsilon: Error tolerance margin in SVR

## Feature Scaling and Pipeline

StandardScaler is used to standardize numerical
features.

A machine learning pipeline combines feature scaling
and model training to maintain consistent preprocessing
and reduce the risk of data leakage.

## Data Visualization

- Normal vs Attack Traffic Distribution
- Linear Kernel Decision Boundary
- Polynomial Kernel Decision Boundary
- RBF Kernel Decision Boundary
- Confusion Matrix Visualization

## Installation

Install the required Python libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Project Outcomes

- Classification of normal and attack network traffic.
- Prediction of network traffic volume.
- Comparison of different SVM kernels.
- Understanding the impact of hyperparameters.
- Performance evaluation of classification and
  regression models.

## Conclusion

This project demonstrates the practical application
of Support Vector Machine algorithms in cybersecurity.

It highlights how machine learning can support network
traffic analysis, threat identification, and predictive
analytics.

## Author

**Mouneshwaran M**

Data Science & Analytics

- GitHub: https://github.com/Mouneshwaranmc
- LinkedIn: https://www.linkedin.com/in/mouneshwaranm
