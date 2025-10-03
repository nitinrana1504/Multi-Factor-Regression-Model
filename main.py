import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler
import json

st.set_page_config(page_title="Factor Attribution Dashboard", layout="wide")
st.title("📊 Multi-Factor Regression Model")

# Step 1: Upload CSV
uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    # Load data
    df = pd.read_csv(uploaded_file, parse_dates=["Date"], index_col="Date")
    
    st.subheader("📑 Data Preview")
    st.dataframe(df.head())

    # Step 2: Choose target + number of factors
    st.subheader("⚡ Choose Target & Factors")

    target_variable = st.radio(
        "Select Target Variable",
        df.columns,
        horizontal=True
    )

    number_factors = st.slider(
        "Select Number of Factors",
        1,
        len(df.columns) - 1,
        5
    )

    if st.button("🚀 Run Analysis"):
        correlation_matrix = df.corr()

        # Factor selection function (excluding target)
        def factors_selection(corr_matrix, target_variable, number_factors):
            target_corr = corr_matrix[target_variable].drop(labels=[target_variable])
            top_factors = target_corr.abs().sort_values(ascending=False).head(number_factors).index.tolist()
            return top_factors

        factors = factors_selection(correlation_matrix, target_variable, number_factors)
        st.write("### 🔎 Selected Factors:", factors)

        # --- Heatmap ---
        st.subheader("🔗 Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(10,6))
        sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        st.pyplot(fig)

        # --- Pairplot ---
        st.subheader("📈 Pairplot")
        sns.pairplot(df[[target_variable] + factors], diag_kind="kde")
        st.pyplot(plt.gcf())
        plt.clf()

        # --- Line plots ---
        st.subheader(f"📊 Time-Series Comparison{target_variable} vs Top Factors")
        num_factors = len(factors)
        n_cols = 3
        n_rows = (num_factors + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten()

        for i, factor in enumerate(factors):
            sns.lineplot(x=df.index, y=df[target_variable], label=target_variable, color="blue", ax=axes[i])
            sns.lineplot(x=df.index, y=df[factor], label=factor, color="orange", ax=axes[i])
            axes[i].tick_params(axis="x", rotation=45)
        st.pyplot(fig)

        # --- Histograms (Distributions) ---
        st.subheader("📊 Distribution of Factors & Target")
        i = 1
        fig, axes = plt.subplots(3, 3, figsize=(12, 8))
        axes = axes.flatten()

        for idx, col in enumerate(factors):
            sns.histplot(df[col], kde=True, ax=axes[idx])
            axes[idx].set_title(f"Distribution of {col}")
        # Target distribution in last subplot
        sns.histplot(df[target_variable], kde=True, ax=axes[len(factors)])
        axes[len(factors)].set_title(f"Distribution of {target_variable}")

        plt.tight_layout()
        st.pyplot(fig)

        # --- Rolling Correlation ---
        st.subheader("🔄 Rolling 60-Day Correlation")
        window = 60
        fig, ax = plt.subplots(figsize=(12,6))
        for factor in factors:
            rolling_corr = df[target_variable].rolling(window).corr(df[factor])
            ax.plot(df.index, rolling_corr, label=f"{target_variable} vs {factor}")
        plt.tight_layout()
        ax.legend()
        st.pyplot(fig)

        # --- Regression Models ---
        X = df[factors]
        y = df[target_variable]
        X = sm.add_constant(X)
        model = sm.OLS(y, X).fit()

        st.subheader("📜 OLS Regression Summary")
        st.text(model.summary())

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        ridge = Ridge(alpha=1.0)
        ridge.fit(X_scaled, y)
        lasso = Lasso(alpha=0.1)
        lasso.fit(X_scaled, y)

        ols_coefs = dict(zip(['Intercept'] + factors, model.params))
        ridge_coefs = dict(zip(factors, ridge.coef_))
        lasso_coefs = dict(zip(factors, lasso.coef_))

        factor_contributions = {factor: float(ols_coefs[factor] * X[factor].sum()) for factor in factors}

        # --- JSON Output ---
        output_json = {
            "ols_coefficients": ols_coefs,
            "ridge_coefficients": ridge_coefs,
            "lasso_coefficients": lasso_coefs,
            "factor_contributions": factor_contributions
        }

        st.subheader("📥 Download JSON Report")
        st.download_button("Download JSON",
                           data=json.dumps(output_json, indent=2),
                           file_name="factor_attribution.json",
                           mime="application/json")

        # --- Bar Plot Contributions ---
        st.subheader("📊 Factor Contributions (OLS)")
        fig, ax = plt.subplots(figsize=(8,5))
        ax.bar(factor_contributions.keys(), factor_contributions.values())
        ax.set_title(f"Factor Contributions to {target_variable} (OLS)")
        ax.set_ylabel("Contribution")
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig)

        # --- Interpretation ---
        st.subheader("📝 Interpretation")
        st.write("Positive values indicate factors that contributed to index growth, "
                 "negative values indicate drag. Review OLS, Ridge, and Lasso coefficients for robustness.")
