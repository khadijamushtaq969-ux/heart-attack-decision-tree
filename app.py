
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Heart Attack Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0b1220;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background-color: #111c2e;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 15px;
    color: #94a3b8;
    margin-bottom: 25px;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #f1f5f9;
    margin-top: 15px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(135deg, #17263b, #142c3d);
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #263d52;
    margin-bottom: 10px;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #2dd4bf;
    font-size: 29px;
    font-weight: 800;
    margin-top: 5px;
}

.info-card {
    background-color: #142338;
    padding: 20px;
    border-radius: 12px;
    border-left: 4px solid #2dd4bf;
    margin: 12px 0;
}

div.stButton > button {
    background: linear-gradient(90deg, #0d9488, #14b8a6);
    color: white;
    border: none;
    border-radius: 9px;
    height: 48px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: #0f766e;
    color: white;
    border: none;
}

.stTabs [data-baseweb="tab"] {
    color: #cbd5e1;
    font-weight: 600;
}

hr {
    border-color: #263d52;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("Heart Attack Data Set.csv")


df = load_data()


# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

features = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'exang', 'oldpeak',
    'slope', 'ca', 'thal'
]

x = df[features]
y = df['target']


# --------------------------------------------------
# TRAIN TEST SPLIT
# --------------------------------------------------

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------------------------
# TRAIN DECISION TREE MODEL
# --------------------------------------------------

@st.cache_resource
def train_model(x_train, y_train):

    model = DecisionTreeClassifier(
        criterion='gini',
        max_depth=6,
        min_samples_leaf=7,
        random_state=42
    )

    model.fit(x_train, y_train)

    return model


model = train_model(x_train, y_train)


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

y_pred = model.predict(x_test)

accuracy = accuracy_score(y_test, y_pred) * 100

report = classification_report(
    y_test,
    y_pred,
    target_names=['No Heart Attack', 'Heart Attack'],
    output_dict=True
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## ❤️ HeartCare AI")

    st.caption("Machine Learning Prediction System")

    st.divider()

    st.markdown("### Project Information")

    st.write("**Algorithm:** Decision Tree Classifier")
    st.write("**Criterion:** Gini")
    st.write("**Max Depth:** 6")
    st.write("**Min Samples Leaf:** 7")
    st.write("**Test Size:** 20%")

    st.divider()

    st.markdown("### Dataset Information")

    st.write(f"Total Records: **{len(df)}**")
    st.write(f"Total Features: **{len(features)}**")

    st.divider()

    st.markdown("### Developed With")

    st.write("Python")
    st.write("Streamlit")
    st.write("Pandas")
    st.write("Scikit-learn")
    st.write("Matplotlib")

    st.divider()

    st.caption("Heart Attack Prediction | ML Project")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">❤️ Heart Attack Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Intelligent prediction using Decision Tree Machine Learning</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# DASHBOARD METRICS
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Model Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Model Accuracy</div>
        <div class="metric-value">{accuracy:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Records</div>
        <div class="metric-value">{len(df)}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Input Features</div>
        <div class="metric-value">{len(features)}</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Model Depth</div>
        <div class="metric-value">6</div>
    </div>
    """, unsafe_allow_html=True)


st.divider()


# --------------------------------------------------
# NAVIGATION TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "❤️ Patient Prediction",
    "📊 Model Analysis",
    "📁 Dataset Preview"
])


# ==================================================
# TAB 1: PATIENT PREDICTION
# ==================================================

with tab1:

    st.markdown(
        '<div class="section-title">Patient Information</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the patient details below to generate a model prediction."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Personal & Clinical Details")

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=100,
                value=45
            )

            sex = st.selectbox(
                "Sex",
                [0, 1],
                format_func=lambda v: "Female (0)" if v == 0 else "Male (1)"
            )

            cp = st.selectbox(
                "Chest Pain Type",
                [0, 1, 2, 3]
            )

            trestbps = st.number_input(
                "Resting Blood Pressure",
                min_value=80,
                max_value=220,
                value=120
            )

            chol = st.number_input(
                "Cholesterol",
                min_value=100,
                max_value=600,
                value=200
            )

            fbs = st.selectbox(
                "Fasting Blood Sugar",
                [0, 1]
            )

        with col2:

            st.markdown("#### Additional Medical Details")

            restecg = st.selectbox(
                "Resting ECG",
                [0, 1, 2]
            )

            exang = st.selectbox(
                "Exercise Induced Angina",
                [0, 1]
            )

            oldpeak = st.number_input(
                "Oldpeak",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.1
            )

            slope = st.selectbox(
                "Slope",
                [0, 1, 2]
            )

            ca = st.selectbox(
                "Major Vessels (CA)",
                [0, 1, 2, 3, 4]
            )

            thal = st.selectbox(
                "Thal",
                [0, 1, 2, 3]
            )

        st.markdown("---")

        predict_button = st.form_submit_button(
            "🔍 Predict Heart Attack",
            use_container_width=True
        )

    if predict_button:

        patient = pd.DataFrame([{
            'age': age,
            'sex': sex,
            'cp': cp,
            'trestbps': trestbps,
            'chol': chol,
            'fbs': fbs,
            'restecg': restecg,
            'exang': exang,
            'oldpeak': oldpeak,
            'slope': slope,
            'ca': ca,
            'thal': thal
        }])

        prediction = model.predict(patient)[0]

        probabilities = model.predict_proba(patient)[0]

        st.markdown("---")

        st.markdown(
            '<div class="section-title">Prediction Result</div>',
            unsafe_allow_html=True
        )

        if prediction == 1:

            st.error(
                "⚠️ Model Prediction: Heart Attack"
            )

        else:

            st.success(
                "✅ Model Prediction: No Heart Attack"
            )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "No Heart Attack Probability",
                f"{probabilities[0] * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Heart Attack Probability",
                f"{probabilities[1] * 100:.2f}%"
            )

        st.warning(
            "This is an educational machine learning output, "
            "not a medical diagnosis. Prediction probabilities "
            "are not clinical risk estimates. Seek medical care "
            "for health concerns."
        )


# ==================================================
# TAB 2: MODEL ANALYSIS
# ==================================================

with tab2:

    st.markdown(
        '<div class="section-title">Model Performance Analysis</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Classification Report")

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df.round(3),
            use_container_width=True
        )

    with col2:

        st.markdown("#### Feature Importance")

        importance = pd.DataFrame({
            'Feature': features,
            'Importance': model.feature_importances_
        }).sort_values(
            by='Importance',
            ascending=True
        )

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.barh(
            importance['Feature'],
            importance['Importance'],
            color='#14b8a6'
        )

        ax.set_xlabel("Importance")
        ax.set_title("Decision Tree Feature Importance")

        fig.patch.set_facecolor("#ffffff")

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.markdown("#### Decision Tree Visualization")

    with st.expander("View Decision Tree Structure"):

        fig, ax = plt.subplots(figsize=(22, 12))

        plot_tree(
            model,
            feature_names=features,
            class_names=['No Heart Attack', 'Heart Attack'],
            filled=True,
            rounded=True,
            fontsize=8,
            ax=ax
        )

        st.pyplot(fig)
        plt.close(fig)


# ==================================================
# TAB 3: DATASET PREVIEW
# ==================================================

with tab3:

    st.markdown(
        '<div class="section-title">Heart Attack Dataset</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore the dataset used to train the Decision Tree model."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Dataset Rows",
            df.shape[0]
        )

    with col2:

        st.metric(
            "Dataset Columns",
            df.shape[1]
        )

    st.markdown("#### Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.markdown("#### Target Distribution")

    target_counts = df['target'].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        ['No Heart Attack (0)', 'Heart Attack (1)'],
        [
            target_counts.get(0, 0),
            target_counts.get(1, 0)
        ],
        color=['#0d9488', '#f97316']
    )

    ax.set_ylabel("Number of Records")
    ax.set_title("Target Class Distribution")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Dataset Information")

    st.write("Missing Values")

    st.dataframe(
        df.isnull().sum().rename("Missing Values"),
        use_container_width=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8; padding:15px;">
        <b>Heart Attack Prediction System</b><br>
        Built with Python, Scikit-learn & Streamlit<br>
        Machine Learning Project | Decision Tree Classifier
    </div>
    """,
    unsafe_allow_html=True
)
