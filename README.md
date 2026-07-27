<div align="center">

# 📊 Employee Attrition Prediction & Inferential Statistics Dashboard

### *IBM HR Analytics • SMOTE • Chi-Square Tests • Shapiro-Wilk • Paired t-Tests • UN SDGs*

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Render-00c7b7?style=for-the-badge&logo=render&logoColor=white)]([https://employee-attrition-prediction.onrender.com](https://employee-attrition-prediction-u7wt.onrender.com/))
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.3-228B22?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

---

### 🌐 **Live Interactive Web Application**: [employee-attrition-prediction.onrender.com](https://employee-attrition-prediction.onrender.com)

</div>

---

## 📌 Executive Summary

Organizations face severe financial and operational losses when key employees leave unexpectedly. Replacing a skilled employee costs **50% to 200% of their annual salary** in recruitment expenses, onboarding, and lost productivity.

This project delivers an end-to-end Machine Learning pipeline and an interactive **Glassmorphism Web Application** for predicting employee attrition using the **IBM HR Analytics Dataset** ($N = 1,470$ employees, 35 features). Grounded in **inferential statistics**, the project applies Chi-Square independence tests, Shapiro-Wilk normality tests, Paired t-tests across model pairs, and evaluates minority class balancing using **SMOTE** (Synthetic Minority Over-sampling Technique).

---

## ✨ Key Features & Highlights

- 🎯 **Real-time Employee Attrition Predictor**: Interactive HR tool computing instant attrition risk percentages (%), risk tiers (**Low / Medium / High**), top risk drivers, and actionable retention recommendations.
- 📐 **Rigorous Inferential Statistics**:
  - **Chi-Square ($\chi^2$) Test of Independence**: Identified **`OverTime`** ($\chi^2 = 136.53, p < 10^{-30}$, Cramér's V = $0.305$) as the #1 statistically significant predictor of attrition.
  - **Shapiro-Wilk Test**: Verified fold accuracy score normality ($p > 0.05$), validating parametric paired t-tests.
  - **Paired t-Tests**: Evaluated pairwise model performance differences ($H_0: \mu_A = \mu_B$) across cross-validation folds.
- ⚡ **4 ML Models $\times$ 3 Sampling Techniques**: Compared **Logistic Regression, Random Forest, XGBoost, and Support Vector Machine (SVM)** across **Stratified K-Fold ($k=10$)**, **Bootstrap Sampling (10 iterations)**, and **SMOTE + K-Fold**.
- 🌐 **UN Sustainable Development Goals (SDGs)**: Integrated workplace analysis addressing **SDG 3, 9, 11, 12, and 13**.
- 📓 **Comprehensive Jupyter Notebook**: Complete self-contained notebook ([`Employee_Attrition_Prediction_Inferential_Statistics.ipynb`](Employee_Attrition_Prediction_Inferential_Statistics.ipynb)) with mathematical proofs and plots.

---

## 📐 Inferential Statistics Concepts & Formulas

### 1. Chi-Square ($\chi^2$) Test of Independence
Evaluates whether categorical attributes (e.g. `OverTime`, `MaritalStatus`, `Department`) have a statistically significant relationship with `Attrition`:
$$\chi^2 = \sum_{i=1}^{r} \sum_{j=1}^{c} \frac{(O_{ij} - E_{ij})^2}{E_{ij}}$$
*Effect size measured via **Cramér's V** ($V = \sqrt{\frac{\chi^2}{N \cdot (\min(k, r) - 1)}}$).*

### 2. Shapiro-Wilk Test of Normality
Verifies whether accuracy scores across folds follow a Gaussian distribution ($p > 0.05$):
$$W = \frac{\left(\sum_{i=1}^n a_i x_{(i)}\right)^2}{\sum_{i=1}^n (x_i - \bar{x})^2}$$

### 3. Paired t-Test for Model Comparison
Evaluates whether performance differences between model pairs are statistically meaningful or due to random sampling variation:
$$t = \frac{\bar{d}}{s_d / \sqrt{k}}$$
*where $d_i = Acc_{A, i} - Acc_{B, i}$, $\bar{d}$ is the mean fold difference, and $s_d$ is the standard deviation.*

---

## 📊 Machine Learning & Sampling Benchmark Results

All 4 models were evaluated across 10-fold cross-validation folds:

| Sampling Strategy | Machine Learning Model | Mean Accuracy (± Std) | Mean F1-Score | Mean ROC-AUC |
| :--- | :--- | :--- | :--- | :--- |
| **Stratified K-Fold ($k=10$)** | **XGBoost** 🏆 | **87.89% ± 2.11%** | **55.91%** | **89.09%** |
| **Stratified K-Fold ($k=10$)** | Random Forest | 87.55% ± 2.46% | 45.04% | 87.86% |
| **Stratified K-Fold ($k=10$)** | Logistic Regression | 86.39% ± 2.46% | 52.07% | 87.62% |
| **Stratified K-Fold ($k=10$)** | Support Vector Machine (SVM) | 85.71% ± 1.46% | 38.83% | 86.12% |
| **SMOTE + K-Fold (Balanced)** | **XGBoost** 🎯 | **86.67% ± 2.11%** | **57.78%** | **88.48%** |
| **SMOTE + K-Fold (Balanced)** | Random Forest | 86.33% ± 3.08% | 53.50% | 88.68% |
| **SMOTE + K-Fold (Balanced)** | Logistic Regression | 80.13% ± 2.67% | 55.71% | 87.33% |
| **Bootstrap Sampling** | XGBoost | 86.78% ± 1.22% | 52.58% | 87.61% |
| **Bootstrap Sampling** | Random Forest | 86.97% ± 1.48% | 44.18% | 86.85% |

---

## 🌐 United Nations SDGs Addressed

| SDG | Goal | How This Project Relates |
| :--- | :--- | :--- |
| **SDG 3** | **Good Health & Well-being** | Identifying overworked employees (heavy OverTime) to prevent burnout and support workplace mental health. |
| **SDG 9** | **Industry, Innovation & Infrastructure** | Applying machine learning & inferential statistical rigor to modernize HR decision-making. |
| **SDG 11** | **Sustainable Cities & Communities** | Preserving stable employment reduces economic volatility in local communities. |
| **SDG 12** | **Responsible Consumption & Production** | Minimizing unnecessary hiring/firing cycles reduces corporate resource waste. |
| **SDG 13** | **Climate Action** | Promoting flexible work options and reduced commuting lowers carbon emissions. |

---

## 📁 Repository Structure

```
Employee-Attrition-Prediction/
├── app/
│   ├── server.py               # Flask REST API server & prediction endpoints
│   ├── static/
│   │   ├── css/style.css       # Custom Glassmorphism dark-theme styling
│   │   └── js/app.js           # Interactive Chart.js logic & REST API client
│   └── templates/
│       └── index.html          # Multi-tab dashboard template
├── src/
│   ├── data_loader.py          # Data ingestion & categorical encoding
│   ├── dataset_generator.py     # IBM HR Analytics dataset generator
│   ├── eda_stats.py            # Chi-Square tests & Cramér's V effect size
│   ├── sampling.py             # Stratified K-Fold, Bootstrap, & SMOTE sampling
│   ├── model_trainer.py        # ML training & fold-wise cross-validation
│   ├── statistical_tests.py    # Shapiro-Wilk normality & Paired t-tests
│   └── train_and_evaluate.py   # Main pipeline orchestrator
├── data/
│   ├── ibm_hr_attrition.csv    # IBM HR Analytics dataset (1,470 rows, 35 features)
│   ├── results.json            # Pre-computed statistical benchmark results
│   └── model_artifacts.pkl     # Production ML model & scaler artifacts
├── Employee_Attrition_Prediction_Inferential_Statistics.ipynb # Complete Jupyter Notebook
├── Procfile                    # Production WSGI process file for Render
├── render.yaml                 # Render Blueprint configuration
├── requirements.txt            # Python dependency requirements
└── README.md                   # Project documentation
```

---

## ⚙️ Local Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/srajankumar1/Employee-Attrition-Prediction.git
cd Employee-Attrition-Prediction
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run full statistical training pipeline
```bash
python src/train_and_evaluate.py
```

### 4. Launch the Web Application
```bash
python app/server.py
```
Open **`http://127.0.0.1:5001`** in your browser! 🚀

---

## 👨‍💻 Author

**Srajan Kumar**  
- **GitHub**: [@srajankumar1](https://github.com/srajankumar1)  
- **Live Demo**: [employee-attrition-prediction.onrender.com]([https://employee-attrition-prediction-u7wt.onrender.com/])

---

## 📜 License
This project is open-source under the [MIT License](LICENSE).
