# src/experiments.py

import os
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve
from sklearn.tree import DecisionTreeClassifier
import numpy as np

def run_experiments(models, X_train, y_train):

    os.makedirs("results", exist_ok=True)

    # Logistic Regression learning curve
    train_sizes, train_scores, val_scores = learning_curve(
        models["Logistic Regression"], X_train, y_train, cv=5
    )

    plt.figure()
    plt.plot(train_sizes, train_scores.mean(axis=1), label="Training Score")
    plt.plot(train_sizes, val_scores.mean(axis=1), label="Validation Score")
    plt.xlabel("Training Size")
    plt.ylabel("Score")
    plt.title("Learning Curve - Logistic Regression")
    plt.legend()
    plt.savefig("results/learning_curve_lr.png")
    plt.close()

    # Deep Decision Tree learning curve
    deep_tree = DecisionTreeClassifier(max_depth=None, random_state=42)

    train_sizes, train_scores, val_scores = learning_curve(
        deep_tree, X_train, y_train, cv=5
    )

    plt.figure()
    plt.plot(train_sizes, train_scores.mean(axis=1), label="Training Score")
    plt.plot(train_sizes, val_scores.mean(axis=1), label="Validation Score")
    plt.xlabel("Training Size")
    plt.ylabel("Score")
    plt.title("Learning Curve - Deep Decision Tree")
    plt.legend()
    plt.savefig("results/learning_curve_dt.png")
    plt.close()