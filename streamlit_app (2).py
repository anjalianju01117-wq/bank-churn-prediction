import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Churn Risk Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.8rem;
    color: #1a1a2e;
    text-align: center;
    margin-bottom: 0.2rem;
}

.subtitle {
    text-align: center;
    color: #555;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

.metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border-radius: 12px;
    padding: 1.2rem;
    color: white;
    text-align: center;
    margin-bottom: 1rem;
}

.metric-card h2 {
    font-size: 2rem;
    margin: 0;
    color: #e94560;
}

.metric-card p {
    margin: 0;
    font-size: 0.85rem;
    color: #aaa;
}

.risk-high {
    background: linear-gradient(135deg, #e94560, #c0392b);
    border-radius: 12px;
    padding: 1.5rem;
    color: white;
    text-align: center;
    font-size: 1.3rem;
    font-weight: bold;
}

.risk-low {
    background: linear-gradient(135deg, #0f3460, #16a085);
    border-radius: 12px;
    padding: 1.5rem;
    color: white;
    text-align: center;
    font-size: 1.3rem;
    font-weight: bold;
}

.section-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    color: #1a1a2e;
    border-left: 4px solid #e94560;
    padding-left: 0.8rem;
    margin: 1.5rem 0 1rem 0;
}

.stButton > button {
    background: linear-gradient(135deg, #e94560, #c0392b);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    font-size: 1rem;
    font-weight: 500;
    width: 100%;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(233,69,96,0.4);
}

.sidebar .sidebar-content {
    background: #1a1a2e;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD & PREPARE DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        # Generate synthetic data if no file uploaded
        np.random.seed(42)
        n = 10000
        df = pd.DataFrame({
            'CustomerId': range(1, n+1),
            'Surname': ['Customer']*n,
            'CreditScore': np.random.randint(350, 850, n),
            'Geography': np.random.choice(['France', 'Spain', 'Germany'], n, p=[0.5, 0.25, 0.25]),
            'Gender': np.random.choice(['Male', 'Female'], n),
            'Age': np.random.randint(18, 75, n),
            'Tenure': np.random.randint(0, 10, n),
            'Balance': np.random.choice([0, *np.random.uniform(10000, 250000, n-2000)], n),
            'NumOfProducts': np.random.choice([1, 2, 3, 4], n, p=[0.5, 0.35, 0.1, 0.05]),
            'HasCrCard': np.random.choice([0, 1], n, p=[0.3, 0.7]),
            'IsActiveMember': np.random.choice([0, 1], n, p=[0.4, 0.6]),
            'EstimatedSalary': np.random.uniform(10000, 200000, n),
            'Exited': np.random.choice([0, 1], n, p=[0.8, 0.2])
        })
    return df


@st.cache_data
def preprocess_and_train(df):
    data = df.copy()
    drop_cols = [c for c in ['CustomerId', 'Surname'] if c in data.columns]
    data.drop(columns=drop_cols, inplace=True)

    # Feature engineering
    data['Balance_Salary_Ratio'] = data['Balance'] / (data['EstimatedSalary'] + 1)
    data['Age_Tenure_Interaction'] = data['Age'] * data['Tenure']
    data['Product_Engagement'] = data['NumOfProducts'] * data['IsActiveMember']

    data = pd.get_dummies(data, columns=['Geography', 'Gender'], drop_first=False)

    X = data.drop('Exited', axis=1)
    y = data['Exited']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42)
    }

    results = {}
    trained = {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        y_prob = model.predict_proba(X_test_s)[:, 1]
        results[name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_prob)
        }
        trained[name] = model

    return X, y, X_train_s, X_test_s, y_train, y_test, scaler, trained, results, X.columns.tolist()


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.markdown("## 🏦 Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Home",
    "📊 EDA Dashboard",
    "🤖 Model Performance",
    "🎯 Churn Risk Calculator",
    "🔮 What-If Simulator"
])

st.sidebar.markdown("---")
st.sidebar.markdown("### 📁 Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=['csv'])

df = load_data(uploaded_file)
(X, y, X_train_s, X_test_s, y_train, y_test,
 scaler, trained_models, results, feature_cols) = preprocess_and_train(df)

best_model_name = max(results, key=lambda k: results[k]['ROC-AUC'])
best_model = trained_models[best_model_name]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Best Model:** {best_model_name}")
st.sidebar.markdown(f"**ROC-AUC:** {results[best_model_name]['ROC-AUC']:.4f}")
st.sidebar.markdown(f"**Dataset Size:** {len(df):,} rows")


# ─────────────────────────────────────────────
# PAGE: HOME
# ─────────────────────────────────────────────
if page == "🏠 Home":
    st.markdown('<div class="main-title">🏦 Bank Churn Risk Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Predictive Modeling & Risk Scoring for Customer Churn | European Bank</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    churn_rate = df['Exited'].mean() * 100
    total = len(df)
    churned = df['Exited'].sum()

    with col1:
        st.markdown(f'<div class="metric-card"><h2>{total:,}</h2><p>Total Customers</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h2>{churned:,}</h2><p>Churned Customers</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h2>{churn_rate:.1f}%</h2><p>Churn Rate</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><h2>{results[best_model_name]["ROC-AUC"]:.3f}</h2><p>Best ROC-AUC</p></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    ### About This Project
    This application provides an **end-to-end churn prediction intelligence system** for European bank customers.
    It uses machine learning models to assign churn risk probabilities, helping banks take **proactive retention actions**.

    **Navigate using the sidebar to:**
    - 📊 Explore the data with interactive charts
    - 🤖 Compare ML model performances
    - 🎯 Calculate churn risk for any customer
    - 🔮 Simulate what-if scenarios
    """)


# ─────────────────────────────────────────────
# PAGE: EDA
# ─────────────────────────────────────────────
elif page == "📊 EDA Dashboard":
    st.markdown('<div class="main-title">📊 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Churn Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        counts = df['Exited'].value_counts()
        colors = ['#0f3460', '#e94560']
        ax.pie(counts, labels=['Retained', 'Churned'], colors=colors,
               autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('#f8f9fa')
        st.pyplot(fig)

    with col2:
        st.markdown('<div class="section-header">Churn by Geography</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        geo_churn = df.groupby('Geography')['Exited'].mean() * 100
        bars = ax.bar(geo_churn.index, geo_churn.values, color=['#0f3460', '#e94560', '#533483'])
        ax.set_ylabel('Churn Rate (%)')
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('#f8f9fa')
        for bar, val in zip(bars, geo_churn.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold')
        st.pyplot(fig)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="section-header">Age Distribution by Churn</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        df[df['Exited'] == 0]['Age'].plot(kind='hist', ax=ax, alpha=0.6, color='#0f3460', label='Retained', bins=30)
        df[df['Exited'] == 1]['Age'].plot(kind='hist', ax=ax, alpha=0.6, color='#e94560', label='Churned', bins=30)
        ax.legend()
        ax.set_xlabel('Age')
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('#f8f9fa')
        st.pyplot(fig)

    with col4:
        st.markdown('<div class="section-header">Credit Score vs Churn</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        df.boxplot(column='CreditScore', by='Exited', ax=ax,
                   boxprops=dict(color='#0f3460'),
                   medianprops=dict(color='#e94560', linewidth=2))
        ax.set_xlabel('Exited (0=No, 1=Yes)')
        ax.set_ylabel('Credit Score')
        plt.suptitle('')
        ax.set_title('')
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('#f8f9fa')
        st.pyplot(fig)

    st.markdown('<div class="section-header">Correlation Heatmap</div>', unsafe_allow_html=True)
    num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
                'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Exited']
    available = [c for c in num_cols if c in df.columns]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(df[available].corr(), annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, ax=ax, linewidths=0.5)
    fig.patch.set_facecolor('#f8f9fa')
    st.pyplot(fig)


# ─────────────────────────────────────────────
# PAGE: MODEL PERFORMANCE
# ─────────────────────────────────────────────
elif page == "🤖 Model Performance":
    st.markdown('<div class="main-title">🤖 Model Performance</div>', unsafe_allow_html=True)

    results_df = pd.DataFrame(results).T.round(4)
    st.markdown('<div class="section-header">Model Comparison Table</div>', unsafe_allow_html=True)
    st.dataframe(results_df.style.highlight_max(axis=0, color='#e9456044'), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">ROC-AUC Comparison</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ['#0f3460', '#e94560', '#533483', '#16a085']
        bars = ax.barh(list(results.keys()), [results[m]['ROC-AUC'] for m in results], color=colors)
        ax.set_xlim(0.5, 1.0)
        ax.set_xlabel('ROC-AUC Score')
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('#f8f9fa')
        for bar, val in zip(bars, [results[m]['ROC-AUC'] for m in results]):
            ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                    f'{val:.4f}', va='center', fontsize=10, fontweight='bold')
        st.pyplot(fig)

    with col2:
        st.markdown('<div class="section-header">F1-Score Comparison</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.barh(list(results.keys()), [results[m]['F1-Score'] for m in results], color=colors)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel('F1-Score')
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('#f8f9fa')
        for bar, val in zip(bars, [results[m]['F1-Score'] for m in results]):
            ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                    f'{val:.4f}', va='center', fontsize=10, fontweight='bold')
        st.pyplot(fig)

    # Feature Importance
    st.markdown('<div class="section-header">Feature Importance (Random Forest)</div>', unsafe_allow_html=True)
    rf_model = trained_models['Random Forest']
    importances = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(10, 5))
    importances.plot(kind='barh', ax=ax, color='#e94560')
    ax.set_xlabel('Importance Score')
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('#f8f9fa')
    st.pyplot(fig)


# ─────────────────────────────────────────────
# PAGE: CHURN RISK CALCULATOR
# ─────────────────────────────────────────────
elif page == "🎯 Churn Risk Calculator":
    st.markdown('<div class="main-title">🎯 Churn Risk Calculator</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Enter customer details to get their churn probability score</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        credit_score = st.slider("Credit Score", 300, 850, 650)
        age = st.slider("Age", 18, 80, 35)
        tenure = st.slider("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Account Balance (€)", 0, 300000, 50000, step=1000)

    with col2:
        num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
        has_cr_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
        is_active = st.selectbox("Is Active Member?", ["Yes", "No"])
        salary = st.number_input("Estimated Salary (€)", 10000, 300000, 80000, step=1000)

    with col3:
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        model_choice = st.selectbox("Select Model", list(trained_models.keys()))
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🔍 Calculate Churn Risk")

    if predict_btn:
        # Build input
        input_dict = {
            'CreditScore': credit_score, 'Age': age, 'Tenure': tenure,
            'Balance': balance, 'NumOfProducts': num_products,
            'HasCrCard': 1 if has_cr_card == "Yes" else 0,
            'IsActiveMember': 1 if is_active == "Yes" else 0,
            'EstimatedSalary': salary,
            'Balance_Salary_Ratio': balance / (salary + 1),
            'Age_Tenure_Interaction': age * tenure,
            'Product_Engagement': num_products * (1 if is_active == "Yes" else 0),
            'Geography_France': 1 if geography == 'France' else 0,
            'Geography_Germany': 1 if geography == 'Germany' else 0,
            'Geography_Spain': 1 if geography == 'Spain' else 0,
            'Gender_Female': 1 if gender == 'Female' else 0,
            'Gender_Male': 1 if gender == 'Male' else 0,
        }

        input_df = pd.DataFrame([input_dict])
        for col in feature_cols:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[feature_cols]
        input_scaled = scaler.transform(input_df)

        model = trained_models[model_choice]
        prob = model.predict_proba(input_scaled)[0][1]
        pred = model.predict(input_scaled)[0]

        st.markdown("---")
        col_r1, col_r2, col_r3 = st.columns(3)

        with col_r1:
            risk_class = "risk-high" if prob >= 0.5 else "risk-low"
            status = "⚠️ HIGH CHURN RISK" if prob >= 0.5 else "✅ LOW CHURN RISK"
            st.markdown(f'<div class="{risk_class}">{status}</div>', unsafe_allow_html=True)

        with col_r2:
            st.markdown(f'<div class="metric-card"><h2>{prob*100:.1f}%</h2><p>Churn Probability</p></div>', unsafe_allow_html=True)

        with col_r3:
            risk_level = "High" if prob >= 0.7 else "Medium" if prob >= 0.4 else "Low"
            st.markdown(f'<div class="metric-card"><h2>{risk_level}</h2><p>Risk Category</p></div>', unsafe_allow_html=True)

        # Gauge chart
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(['Churn Probability'], [prob], color='#e94560' if prob >= 0.5 else '#0f3460', height=0.4)
        ax.barh(['Churn Probability'], [1 - prob], left=[prob], color='#eee', height=0.4)
        ax.set_xlim(0, 1)
        ax.set_xlabel('Probability')
        ax.text(prob/2, 0, f'{prob*100:.1f}%', ha='center', va='center', color='white', fontweight='bold', fontsize=14)
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('#f8f9fa')
        st.pyplot(fig)

        if prob >= 0.5:
            st.warning("**Recommended Actions:** Offer personalized retention packages, increase engagement touchpoints, review product fit.")
        else:
            st.success("**Customer Status:** Low churn risk. Continue standard engagement and consider upsell opportunities.")


# ─────────────────────────────────────────────
# PAGE: WHAT-IF SIMULATOR
# ─────────────────────────────────────────────
elif page == "🔮 What-If Simulator":
    st.markdown('<div class="main-title">🔮 What-If Scenario Simulator</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Simulate how changing customer attributes affects churn probability</div>', unsafe_allow_html=True)

    st.info("Adjust the sliders to see how each factor impacts churn probability in real-time.")

    col1, col2 = st.columns(2)

    with col1:
        sim_credit = st.slider("Credit Score", 300, 850, 600, key='sim_credit')
        sim_age = st.slider("Age", 18, 80, 40, key='sim_age')
        sim_balance = st.slider("Balance (€)", 0, 250000, 80000, step=5000, key='sim_balance')
        sim_products = st.slider("Number of Products", 1, 4, 2, key='sim_products')

    with col2:
        sim_active = st.selectbox("Is Active Member?", ["Yes", "No"], key='sim_active')
        sim_tenure = st.slider("Tenure (years)", 0, 10, 3, key='sim_tenure')
        sim_salary = st.slider("Estimated Salary (€)", 10000, 200000, 90000, step=5000, key='sim_salary')
        sim_geo = st.selectbox("Geography", ["France", "Germany", "Spain"], key='sim_geo')

    def get_prob(credit, age, balance, products, active, tenure, salary, geo):
        d = {
            'CreditScore': credit, 'Age': age, 'Tenure': tenure,
            'Balance': balance, 'NumOfProducts': products,
            'HasCrCard': 1, 'IsActiveMember': 1 if active == "Yes" else 0,
            'EstimatedSalary': salary,
            'Balance_Salary_Ratio': balance / (salary + 1),
            'Age_Tenure_Interaction': age * tenure,
            'Product_Engagement': products * (1 if active == "Yes" else 0),
            'Geography_France': 1 if geo == 'France' else 0,
            'Geography_Germany': 1 if geo == 'Germany' else 0,
            'Geography_Spain': 1 if geo == 'Spain' else 0,
            'Gender_Female': 0, 'Gender_Male': 1,
        }
        inp = pd.DataFrame([d])
        for col in feature_cols:
            if col not in inp.columns:
                inp[col] = 0
        inp = inp[feature_cols]
        inp_s = scaler.transform(inp)
        return best_model.predict_proba(inp_s)[0][1]

    current_prob = get_prob(sim_credit, sim_age, sim_balance, sim_products,
                            sim_active, sim_tenure, sim_salary, sim_geo)

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        risk_class = "risk-high" if current_prob >= 0.5 else "risk-low"
        status = "⚠️ HIGH RISK" if current_prob >= 0.5 else "✅ LOW RISK"
        st.markdown(f'<div class="{risk_class}">{status}<br><span style="font-size:2rem">{current_prob*100:.1f}%</span></div>', unsafe_allow_html=True)

    with col_b:
        # Show sensitivity analysis
        st.markdown("**Sensitivity: What reduces churn most?**")
        scenarios = {
            'Make Active': get_prob(sim_credit, sim_age, sim_balance, sim_products, "Yes", sim_tenure, sim_salary, sim_geo),
            '+100 Credit Score': get_prob(min(sim_credit+100, 850), sim_age, sim_balance, sim_products, sim_active, sim_tenure, sim_salary, sim_geo),
            'Add Product': get_prob(sim_credit, sim_age, sim_balance, min(sim_products+1, 4), sim_active, sim_tenure, sim_salary, sim_geo),
            '+2 Years Tenure': get_prob(sim_credit, sim_age, sim_balance, sim_products, sim_active, min(sim_tenure+2, 10), sim_salary, sim_geo),
        }
        fig, ax = plt.subplots(figsize=(5, 3))
        names = list(scenarios.keys())
        vals = [current_prob - v for v in scenarios.values()]
        colors_s = ['#16a085' if v > 0 else '#e94560' for v in vals]
        ax.barh(names, vals, color=colors_s)
        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_xlabel('Change in Churn Probability')
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('#f8f9fa')
        st.pyplot(fig)

    st.markdown("---")
    st.markdown("*Green bars = reduces churn risk | Red bars = increases churn risk*")
