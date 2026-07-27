<div align="center">

# 📊 Employee Attrition Prediction & Inferential Statistics Dashboard

### *Machine Learning • Inferential Statistics • Interactive HR Analytics Dashboard*

<img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Flask-3.1-000000?style=for-the-badge&logo=flask&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-Latest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
<img src="https://img.shields.io/badge/XGBoost-Latest-228B22?style=for-the-badge"/>
<img src="https://img.shields.io/badge/SMOTE-Balanced-success?style=for-the-badge"/>
<img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge"/>

<br><br>

<a href="https://employee-attrition-prediction-u7wt.onrender.com/">
<img src="https://img.shields.io/badge/🚀%20Live%20Demo-Open%20Application-00C7B7?style=for-the-badge"/>
</a>

<a href="https://github.com/srajankumar1/Employee-Attrition-Prediction">
<img src="https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github"/>
</a>

---

### 🌐 **Live Application**

## **https://employee-attrition-prediction-u7wt.onrender.com/**

*A Glassmorphism-powered HR Analytics Dashboard for Employee Attrition Prediction using Machine Learning and Inferential Statistics.*

</div>

---

# 📖 Overview

Employee attrition is one of the most expensive challenges for modern organizations. Replacing an experienced employee can cost **50–200% of their annual salary** due to recruitment, onboarding, training, and productivity loss.

This project combines **Machine Learning**, **Inferential Statistics**, and an **interactive Flask web application** to help HR teams predict employee attrition and understand the statistical factors influencing employee turnover.

Using the **IBM HR Analytics Dataset (1470 employees, 35 features)**, the project performs:

- 📈 Employee Attrition Prediction
- 📊 Statistical Hypothesis Testing
- ⚖️ Model Performance Comparison
- ⚡ Class Imbalance Handling using SMOTE
- 🌍 UN Sustainable Development Goal Mapping

---

# ✨ Features

## 🎯 Interactive Prediction Dashboard

✔ Predict employee attrition probability

✔ Instant risk score (%)

✔ Risk Level Classification

- 🟢 Low Risk
- 🟡 Medium Risk
- 🔴 High Risk

✔ Key factors contributing to attrition

✔ HR retention recommendations

---

## 📊 Inferential Statistics

### ✅ Chi-Square Test of Independence

Determines whether categorical variables significantly influence attrition.

**Most Significant Feature**

| Feature | χ² | p-value | Cramér's V |
|----------|-----|----------|------------|
| **OverTime** | **136.53** | **< 10⁻³⁰** | **0.305** |

---

### ✅ Shapiro-Wilk Normality Test

Verifies whether model accuracy scores follow a normal distribution.

- p > 0.05
- Supports the use of parametric paired t-tests

---

### ✅ Paired t-Test

Compares the performance of ML models across cross-validation folds.

Hypothesis:

- H₀ : No significant difference
- H₁ : Significant difference exists

---

# 🤖 Machine Learning Models

The project compares four supervised learning algorithms.

| Model | Purpose |
|--------|----------|
| Logistic Regression | Linear baseline |
| Random Forest | Ensemble learning |
| XGBoost | Gradient Boosting |
| Support Vector Machine | Margin-based classifier |

---

# ⚡ Sampling Strategies

Three sampling methods were evaluated.

- Stratified 10-Fold Cross Validation
- Bootstrap Sampling
- SMOTE + Stratified K-Fold

---

# 📈 Benchmark Results

| Sampling | Model | Accuracy | F1 Score | ROC-AUC |
|------------|----------------|-----------|----------|---------|
| 🏆 Stratified K-Fold | **XGBoost** | **87.89% ± 2.11%** | **55.91%** | **89.09%** |
| Stratified K-Fold | Random Forest | 87.55% | 45.04% | 87.86% |
| Stratified K-Fold | Logistic Regression | 86.39% | 52.07% | 87.62% |
| Stratified K-Fold | SVM | 85.71% | 38.83% | 86.12% |
| 🎯 SMOTE + K-Fold | **XGBoost** | **86.67%** | **57.78%** | **88.48%** |
| SMOTE + K-Fold | Random Forest | 86.33% | 53.50% | 88.68% |
| SMOTE + K-Fold | Logistic Regression | 80.13% | 55.71% | 87.33% |
| Bootstrap | XGBoost | 86.78% | 52.58% | 87.61% |
| Bootstrap | Random Forest | 86.97% | 44.18% | 86.85% |

---

# 📐 Mathematical Foundations

## Chi-Square Test

\[
\chi^2=\sum \frac{(O-E)^2}{E}
\]

Measures whether two categorical variables are statistically associated.

---

## Shapiro-Wilk Test

\[
W=\frac{\left(\sum a_i x_{(i)}\right)^2}
{\sum(x_i-\bar{x})^2}
\]

Checks normality of model accuracy distributions.

---

## Paired t-Test

\[
t=\frac{\bar d}{s_d/\sqrt{k}}
\]

Determines whether two ML models differ significantly.

---

# 🌍 United Nations Sustainable Development Goals

| SDG | Contribution |
|------|-------------|
| ❤️ SDG 3 | Improve employee well-being by identifying burnout risks |
| 🏭 SDG 9 | Data-driven HR decision making |
| 🏙 SDG 11 | Stable employment contributes to sustainable communities |
| ♻️ SDG 12 | Reduce unnecessary hiring costs and resource waste |
| 🌱 SDG 13 | Encourage flexible work and lower commuting emissions |

---

# 📂 Project Structure

```
Employee-Attrition-Prediction
│
├── app
│   ├── server.py
│   ├── static
│   │     ├── css
│   │     └── js
│   └── templates
│
├── src
│   ├── data_loader.py
│   ├── sampling.py
│   ├── model_trainer.py
│   ├── statistical_tests.py
│   └── train_and_evaluate.py
│
├── data
│   ├── ibm_hr_attrition.csv
│   ├── results.json
│   └── model_artifacts.pkl
│
├── Employee_Attrition_Prediction_Inferential_Statistics.ipynb
├── requirements.txt
├── render.yaml
├── Procfile
└── README.md
```

---

# 🚀 Getting Started

## Clone Repository

```bash
git clone https://github.com/srajankumar1/Employee-Attrition-Prediction.git

cd Employee-Attrition-Prediction
```

---

## Create Virtual Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train Models

```bash
python src/train_and_evaluate.py
```

---

## Launch Application

```bash
python app/server.py
```

Open

```
http://127.0.0.1:5001
```

or visit the deployed application:

## 🌐 https://employee-attrition-prediction-u7wt.onrender.com/

---

# 📸 Dashboard Preview

> *(Add screenshots here)*

```
assets/dashboard.png

assets/prediction.png

assets/statistics.png
```

---

# 🛠 Tech Stack

- Python
- Flask
- Scikit-Learn
- XGBoost
- Pandas
- NumPy
- SciPy
- Matplotlib
- Chart.js
- HTML
- CSS
- JavaScript

---

# 👨‍💻 Author

## **Srajan Kumar**

🎓 Artificial Intelligence & Machine Learning Student

### GitHub

https://github.com/srajankumar1

### Live Demo

https://employee-attrition-prediction-u7wt.onrender.com/

---

# ⭐ If you found this project useful

Please consider giving it a ⭐ on GitHub.

It helps others discover the project and motivates future improvements.

---

## 📜 License

Released under the **MIT License**.
