# src/evaluation.py

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve

def evaluate_models(models, X_train, X_test, y_train, y_test, feature_names):

    os.makedirs("results", exist_ok=True)

    results = []

    plt.figure()

    for name, model in models.items():

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_pred)
        })

        # ROC Curve
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            plt.plot(fpr, tpr, label=name)

    # Save model comparison table
    results_df = pd.DataFrame(results)
    results_df.to_csv("results/model_comparison.csv", index=False)

    # Save ROC curve
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.savefig("results/roc_curve.png")
    plt.close()

    # Feature importance for Random Forest
    if "Random Forest" in models:
        rf = models["Random Forest"]
        rf.fit(X_train, y_train)

        importances = rf.feature_importances_
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False).head(10)

        plt.figure(figsize=(8,6))
        plt.barh(importance_df["Feature"], importance_df["Importance"])
        plt.gca().invert_yaxis()
        plt.title("Top 10 Important Features - Random Forest")
        plt.savefig("results/feature_importance.png")
        plt.close()