# Comparative Study of Machine Learning Models with Bias–Variance Analysis on Structured Data

## 📖 Overview

This project presents a structured empirical study comparing classical machine learning models on tabular data. The objective is to evaluate model generalization performance through bias–variance analysis, cross-validation stability, and ensemble learning comparison.

Rather than focusing solely on predictive accuracy, this study investigates how model complexity, regularization, and ensemble strategies affect generalization behavior on structured datasets.

---

## 📊 Dataset

**Adult Income Dataset**

- ~48,000 samples
- Binary classification task:
  - `0` → Income ≤ 50K
  - `1` → Income > 50K
- Mixed feature types:
  - Numerical (age, hours-per-week, capital-gain, etc.)
  - Categorical (education, occupation, marital-status, etc.)

### Preprocessing Steps

- Handled missing values
- One-hot encoding for categorical features
- Stratified train-test split (80/20)
- Standardization applied via pipeline for linear models

---

## 🧠 Models Evaluated

1. Logistic Regression
2. Decision Tree (controlled depth)
3. Random Forest (ensemble)
4. Gradient Boosting (boosted ensemble)

---

## 🔬 Experimental Methodology

The project includes:

- Structured model comparison using:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - ROC-AUC
- 5-fold cross-validation for generalization stability
- Bias–Variance analysis via Decision Tree depth variation
- Learning curve analysis
- Hyperparameter sensitivity study (regularization strength)
- Feature importance analysis (Random Forest)
- ROC curve comparison

All outputs are saved under the `results/` directory for reproducibility.

---

## 📈 Key Findings

### 1️⃣ Bias–Variance Tradeoff

Increasing Decision Tree depth showed clear overfitting behavior:

- Shallow trees → underfitting (high bias)
- Deep trees → high training accuracy but reduced test accuracy (high variance)
- Moderate depth provided best generalization balance

### 2️⃣ Ensemble Superiority

Ensemble methods (Random Forest & Gradient Boosting) outperformed single Decision Trees due to variance reduction mechanisms:

- Random Forest reduces variance via bagging
- Gradient Boosting improves performance through sequential error correction

Gradient Boosting achieved the highest overall F1 score and cross-validation performance.

### 3️⃣ Cross-Validation Stability

Low standard deviation across folds indicates consistent generalization performance, particularly for ensemble models.

### 4️⃣ Regularization Impact

Logistic Regression performance showed limited sensitivity to regularization strength, suggesting dataset stability and moderate linear separability.

---

## 📊 Results

Saved outputs include:

- `model_comparison.csv` – Structured performance comparison
- `roc_curve.png` – ROC curve comparison across models
- `learning_curve_lr.png` – Learning curve (Logistic Regression)
- `learning_curve_dt.png` – Learning curve (Deep Decision Tree)
- `feature_importance.png` – Top predictive features (Random Forest)

---

## 🏗 Project Structure
# Comparative Study of Machine Learning Models with Bias–Variance Analysis on Structured Data

## 📖 Overview

This project presents a structured empirical study comparing classical machine learning models on tabular data. The objective is to evaluate model generalization performance through bias–variance analysis, cross-validation stability, and ensemble learning comparison.

Rather than focusing solely on predictive accuracy, this study investigates how model complexity, regularization, and ensemble strategies affect generalization behavior on structured datasets.

---

## 📊 Dataset

**Adult Income Dataset**

- ~48,000 samples
- Binary classification task:
  - `0` → Income ≤ 50K
  - `1` → Income > 50K
- Mixed feature types:
  - Numerical (age, hours-per-week, capital-gain, etc.)
  - Categorical (education, occupation, marital-status, etc.)

### Preprocessing Steps

- Handled missing values
- One-hot encoding for categorical features
- Stratified train-test split (80/20)
- Standardization applied via pipeline for linear models

---

## 🧠 Models Evaluated

1. Logistic Regression
2. Decision Tree (controlled depth)
3. Random Forest (ensemble)
4. Gradient Boosting (boosted ensemble)

---

## 🔬 Experimental Methodology

The project includes:

- Structured model comparison using:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - ROC-AUC
- 5-fold cross-validation for generalization stability
- Bias–Variance analysis via Decision Tree depth variation
- Learning curve analysis
- Hyperparameter sensitivity study (regularization strength)
- Feature importance analysis (Random Forest)
- ROC curve comparison

All outputs are saved under the `results/` directory for reproducibility.

---

## 📈 Key Findings

### 1️⃣ Bias–Variance Tradeoff

Increasing Decision Tree depth showed clear overfitting behavior:

- Shallow trees → underfitting (high bias)
- Deep trees → high training accuracy but reduced test accuracy (high variance)
- Moderate depth provided best generalization balance

### 2️⃣ Ensemble Superiority

Ensemble methods (Random Forest & Gradient Boosting) outperformed single Decision Trees due to variance reduction mechanisms:

- Random Forest reduces variance via bagging
- Gradient Boosting improves performance through sequential error correction

Gradient Boosting achieved the highest overall F1 score and cross-validation performance.

### 3️⃣ Cross-Validation Stability

Low standard deviation across folds indicates consistent generalization performance, particularly for ensemble models.

### 4️⃣ Regularization Impact

Logistic Regression performance showed limited sensitivity to regularization strength, suggesting dataset stability and moderate linear separability.

---

## 📊 Results

Saved outputs include:

- `model_comparison.csv` – Structured performance comparison
- `roc_curve.png` – ROC curve comparison across models
- `learning_curve_lr.png` – Learning curve (Logistic Regression)
- `learning_curve_dt.png` – Learning curve (Deep Decision Tree)
- `feature_importance.png` – Top predictive features (Random Forest)

---

## 🏗 Project Structure
AID-Model-Analysis/
│
├── data/
│ └── adult.csv
│
├── src/
│ ├── data_preprocessing.py
│ ├── models.py
│ ├── evaluation.py
│ └── experiments.py
│
├── results/
│
├── main.py
├── requirements.txt
└── README.md


---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python main.py
```

#Future Improvements

Incorporate Neural Networks for structured data

Perform fairness analysis across demographic attributes

Evaluate robustness under distribution shift

Apply SHAP for deeper interpretability

Extend analysis to real-world deployment constraints

#Learning Outcome

This project demonstrates:

Practical understanding of bias–variance tradeoff

Structured experimental design in ML

Proper model evaluation beyond accuracy

Reproducible ML pipeline development
