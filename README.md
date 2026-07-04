# 🩺 Diabetes Disease Classification using Machine Learning

A machine learning project that classifies patients as diabetic or non-diabetic from clinical and demographic features. Seven classification models — spanning linear, probabilistic, kernel-based, and ensemble methods — were trained, tuned, and compared, with and without PCA dimensionality reduction. **Gradient Boosting** was the best-performing model, reaching **96.67% accuracy** and an **F1 score of 77.71%** on the held-out test set.

## 📊 Dataset

The [Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) contains 100,000 patient records sourced from Electronic Health Records, with 8 input features and one binary target.

| Feature | Type | Description |
|---|---|---|
| `gender` | Categorical | Male / Female / Other — label-encoded |
| `age` | Numerical | Patient age in years |
| `hypertension` | Binary | 1 = has hypertension, 0 = no |
| `heart_disease` | Binary | 1 = has heart disease, 0 = no |
| `smoking_history` | Categorical | never / current / former / ever / No info — label-encoded |
| `bmi` | Numerical | Body Mass Index (kg/m²) |
| `HbA1c_level` | Numerical | Glycated haemoglobin level (%) — strong predictor |
| `blood_glucose_level` | Numerical | Fasting blood glucose (mg/dL) — strong predictor |
| `diabetes` (target) | Binary | 1 = diabetic, 0 = non-diabetic |

**Class imbalance:** 91,500 non-diabetic vs. 8,500 diabetic records (~9:1). A stratified sample of **10,000 records** was used for experimentation to reduce training time while preserving the class ratio. No missing values were present.

## 🔍 Project Workflow

### 1. Exploratory Data Analysis
- Grouped histograms of `age`, `bmi`, `HbA1c_level`, and `blood_glucose_level` by diabetes status show `HbA1c_level` and `blood_glucose_level` as the clearest class separators.
- A Pearson correlation heatmap confirmed moderate correlations with no severe multicollinearity — all 8 features were retained.

### 2. Preprocessing
- **Encoding:** `gender` and `smoking_history` label-encoded with `LabelEncoder`.
- **Scaling:** All features standardized with `StandardScaler` (required for distance/gradient-based models like SVM, Logistic Regression, MLP).
- **Split:** Stratified 70% train / 15% validation / 15% test split to preserve class ratio and support unbiased final evaluation.

### 3. Dimensionality Reduction — PCA
`PCA(n_components=5)` was fit **only on the training set** and applied (transform-only) to validation/test sets to avoid data leakage. All 7 classifiers were trained on both the original 8D feature set and the PCA-reduced 5D set for comparison.

### 4. Classification Models
| # | Model | Notes |
|---|---|---|
| 1 | Logistic Regression | Linear baseline, `C=1.0` |
| 2 | Multi-Layer Perceptron (MLP) | 128→64→32 hidden layers, ReLU, Adam, early stopping |
| 3 | SVM — Linear Kernel | `C=1.0` |
| 4 | SVM — RBF Kernel (Grid Search) | Tuned `C`, `gamma` via 3-fold `GridSearchCV` |
| 5 | SVM — RBF Kernel (PSO) | Hyperparameters tuned via Particle Swarm Optimization |
| 6 | Naïve Bayes (Gaussian) | Probabilistic baseline |
| 7 | Gradient Boosting | 200 trees, depth=5, lr=0.05, subsample=0.8 |
| 8 | Random Forest | 200 trees, `class_weight='balanced'` for imbalance |

### 5. Evaluation
All models were evaluated on the held-out test set (1,500 samples) using Accuracy, Precision, Sensitivity (Recall), and F1 Score.

## 📈 Results — Without PCA

| Model | Accuracy | Precision | Sensitivity (Recall) | F1 Score |
|---|---|---|---|---|
| Logistic Regression | 95.47% | 80.81% | 62.02% | 70.18% |
| MLP | 95.53% | 78.70% | 65.89% | 71.73% |
| SVM — Linear | 95.60% | 84.62% | 59.69% | 70.00% |
| SVM — RBF (Grid Search) | 95.87% | 91.36% | 57.36% | 70.48% |
| SVM — RBF (PSO) | 95.80% | ~91% | ~57% | ~70% |
| Naïve Bayes | 89.67% | 43.50% | 67.44% | 52.89% |
| **Gradient Boosting ✅** | **96.67%** | **96.55%** | 65.12% | **77.71%** |
| Random Forest | 96.66% | 93.22% | 65.12% | 76.78% |

**Best model:** Gradient Boosting — highest accuracy, precision, and F1 score, with balanced-class handling and ensemble averaging making it robust to the 9:1 class imbalance.

### Confusion Matrices & Learning Curves
- Naïve Bayes shows the highest false-positive rate (inflated recall, poor precision); SVM RBF (Grid Search) shows the opposite trade-off (best precision, lower recall). Random Forest offers the best overall balance.
- Learning curves show Random Forest and Gradient Boosting converging closely at high accuracy (good fit, minimal overfitting), while Naïve Bayes plateaus early at lower accuracy (underfitting) due to its independence assumption.

## 📉 PCA vs. No-PCA Comparison

| Model | No PCA Accuracy | With PCA Accuracy | Impact |
|---|---|---|---|
| Logistic Regression | 95.47% | ~95% | minimal |
| MLP | 95.53% | ~95% | minimal |
| SVM — Linear | 95.60% | ~95% | minimal |
| SVM — RBF (Grid Search) | 95.87% | ~95% | slight decrease |
| SVM — RBF (PSO) | 95.80% | ~95% | minimal |
| Naïve Bayes | 89.67% | ~89% | negligible |
| Gradient Boosting | 96.60% | ~96% | slight decrease |
| Random Forest | 96.80% | ~95.7% | notable decrease |

**Key finding:** Linear models are largely unaffected by PCA since they already operate in the linear subspace PCA spans. Tree-based ensembles (Random Forest, Gradient Boosting) lose some accuracy under PCA since they rely on original feature scales/splits — the **original 8-feature set is preferred** for these models, while PCA offers marginal computational savings for linear models at negligible accuracy cost.

## 📁 Repository Structure

```
.
├── DIABETES_FINAL.ipynb                 # Full analysis: EDA, preprocessing, PCA, modelling, tuning, evaluation
├── diabetes_prediction_dataset.csv      # Source dataset (100,000 records)
├── Diabetes_Report.docx                 # Full written report with figures & discussion
└── README.md
```

## 🛠️ Tech Stack

- **Python 3**
- `pandas`, `numpy` — data manipulation
- `scikit-learn` — preprocessing, PCA, and models (`LogisticRegression`, `MLPClassifier`, `SVC`, `GaussianNB`, `GradientBoostingClassifier`, `RandomForestClassifier`, `GridSearchCV`)
- `pyswarms` — Particle Swarm Optimization for SVM hyperparameter tuning
- `matplotlib`, `seaborn` — visualization

## ▶️ How to Run

1. Clone the repository
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
   ```
2. Install dependencies
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn pyswarms jupyter
   ```
3. Launch the notebook
   ```bash
   jupyter notebook DIABETES_FINAL.ipynb
   ```
4. Run all cells to reproduce the EDA, preprocessing, PCA, model training/tuning, and evaluation.

## 👥 Team

- Abdallah Hossam
- Mostafa Mokhtar
- Mohamed Mahmoud
- Youssef Essam
- Youssef Morad

**Instructor:** Dr. Manal Tantawi

## 📄 Report

See [`Diabetes_Report.docx`](./Diabetes_Report.docx) for the full write-up with all figures, tables, and detailed analysis.
