# 📊 Factor Attribution Dashboard

An interactive **Streamlit dashboard(https://share.streamlit.io/)** for **multi-factor regression analysis(https://multi-factor-regression-modelgit-7qscrjghg3vgact9dhm5ic.streamlit.app/)**.  
It helps users upload a time-series dataset, select a target variable, identify key factors, and analyze contributions using **OLS, Ridge, and Lasso regression models**.  

---

## 🚀 Features

- 📂 Upload CSV with `Date` column as index  
- 📑 Data preview  
- ⚡ Target & factor selection (auto-selects top correlated factors)  
- 🔗 Correlation heatmap  
- 📈 Pairplot visualization  
- 📊 Time-series comparison plots  
- 📊 Factor & target distributions (histograms with KDE)  
- 🔄 Rolling 60-day correlations  
- 📜 Regression models: **OLS, Ridge, Lasso**  
- 📥 Export JSON report with coefficients & contributions  
- 📝 Interpretation guidance  

---

## 📂 Input File Requirements

- Must include a `Date` column (used as index).  
- Other columns should be numeric (target + factors).  

**Example:**
```csv
Date,Index,Factor1,Factor2,Factor3
2020-01-01,100,1.2,3.4,2.1
2020-01-02,101,1.5,3.2,2.3
```

## ⚙️ Workflow
- Upload CSV → Preview displayed
- Select target + number of factors
- Run analysis → Dashboard generat:
  - Correlation heatmap
  - Pairplot
  - Time-series plots
  - Distributions
  - Rolling correlations
  - Regression outputs (OLS, Ridge, Lasso)
  - Factor contributions (chart + JSON export)

**📊 Example JSON Output:**
```json
{
  "ols_coefficients": {
    "Intercept": 0.05,
    "Factor1": 0.12,
    "Factor2": -0.08
  },
  "ridge_coefficients": {
    "Factor1": 0.11,
    "Factor2": -0.07
  },
  "lasso_coefficients": {
    "Factor1": 0.09,
    "Factor2": 0.00
  },
  "factor_contributions": {
    "Factor1": 24.5,
    "Factor2": -15.2
  }
}
```
## 📦 Installation
Install required Python packages:
```bash
pip install streamlit pandas seaborn matplotlib statsmodels scikit-learn
```
## ▶️ Running the App
Save the code in a file, e.g. main.py, then run:
```bash
streamlit run main.py
```
**OR**

Streamlit(https://multi-factor-regression-modelgit-7qscrjghg3vgact9dhm5ic.streamlit.app/)

## 📝 Interpretation
- **Positive contribution** → factor helped increase target value
- **Negative contribution** → factor acted as a drag
- **OLS** → baseline regression model
- **Ridge** → handles multicollinearity by shrinking coefficients
- **Lasso** → performs feature selection (sets some coefficients to zero)
