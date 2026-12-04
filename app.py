# ============================================================
# AQUASENTINEL AI - COMPLETE STREAMLIT APPLICATION
# ============================================================

# 1. IMPORTS
import os
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit.components.v1 as components


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AquaSentinel AI",
    page_icon="💧",
    layout="wide"
)


# ============================================================
# 3. FILE PATHS
# ============================================================

DATA_PATH = "data/water_potability.csv"
MODEL_PATH = "models/water_quality_model.pkl"
COMPARISON_PATH = "models/model_comparison.csv"
CONFUSION_PATH = "models/confusion_matrix.csv"
REPORT_PATH = "models/classification_report.csv"
IMPORTANCE_PATH = "models/feature_importance.csv"

CHATBOT_URL = (
    "https://vdk-viber-runtime-prod.bot.botpress.host/"
    "edge/?botId=f6193550-3170-4caf-abe7-02a5594960df"
)

FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]


# ============================================================
# 4. DARK NAVY THEME
# ============================================================

st.markdown("""
<style>

    /* MAIN BACKGROUND */

    .stApp {
        background: linear-gradient(
            135deg,
            #071827,
            #102d43,
            #153c55
        ) !important;
        color: #eaf6ff !important;
    }

    [data-testid="stAppViewContainer"] {
        background: #0b2033 !important;
    }

    [data-testid="stHeader"] {
        background: #0b2033 !important;
    }

    [data-testid="stMain"] {
        background: transparent !important;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* HEADINGS */

    h1, h2, h3, h4 {
        color: #55d6ff !important;
    }

    p, li, label {
        color: #e4f2fa !important;
    }

    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li {
        color: #e4f2fa !important;
    }

    /* PROJECT TITLE */

    .main-title {
        font-size: 40px;
        font-weight: 800;
        color: #55d6ff !important;
        text-align: center;
        letter-spacing: 1px;
    }

    .subtitle {
        text-align: center;
        color: #b5d8ec !important;
        font-size: 17px;
        margin-bottom: 25px;
    }

    /* INFORMATION BOX */

    .info-box {
        background: #153b56 !important;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #35c6f4;
        margin-bottom: 18px;
        color: #eaf6ff !important;
    }

    .warning-box {
        background: #49391e !important;
        padding: 18px;
        border-radius: 10px;
        border-left: 5px solid #ffc857;
        color: #fff0c2 !important;
    }

    /* METRIC CARDS */

    div[data-testid="stMetric"] {
        background: #153b56 !important;
        padding: 22px !important;
        border-radius: 14px !important;
        border: 1px solid #28769a !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] label p {
        color: #a9d9ee !important;
        font-size: 15px !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] div {
        color: #55d6ff !important;
        font-size: 30px !important;
        font-weight: bold !important;
    }

    /* INPUT FIELDS */

    .stNumberInput input,
    .stTextInput input,
    .stTextArea textarea {
        background: #102d43 !important;
        color: #ffffff !important;
        border: 1px solid #3686a8 !important;
        border-radius: 8px !important;
    }

    .stSelectbox div[data-baseweb="select"] > div {
        background: #102d43 !important;
        color: #ffffff !important;
        border-color: #3686a8 !important;
    }

    /* TABS */

    button[data-baseweb="tab"] {
        background: #153b56 !important;
        color: #d9f1ff !important;
        border-radius: 8px 8px 0 0 !important;
        font-weight: 600 !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background: #087ca7 !important;
        color: #ffffff !important;
    }

    /* BUTTONS */

    .stButton button,
    .stFormSubmitButton button {
        background: #087ca7 !important;
        color: #ffffff !important;
        border: 1px solid #35c6f4 !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
    }

    .stButton button:hover,
    .stFormSubmitButton button:hover {
        background: #08648a !important;
        border-color: #55d6ff !important;
    }

    /* ALERTS */

    [data-testid="stAlert"] {
        background: #153b56 !important;
        color: #ffffff !important;
        border: 1px solid #3686a8 !important;
    }

    /* DATA TABLES */

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        background: #153b56 !important;
        color: #ffffff !important;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background: #0b2033 !important;
    }

    /* DIVIDERS */

    hr {
        border-color: #31546a !important;
    }

    /* CHATBOT */

    iframe {
        border: 1px solid #28769a !important;
        border-radius: 12px !important;
    }

</style>
""", unsafe_allow_html=True)


# ============================================================
# 5. LOAD MODEL AND DATASET
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_comparison():
    if os.path.exists(COMPARISON_PATH):
        return pd.read_csv(COMPARISON_PATH)
    return pd.DataFrame()


@st.cache_data
def load_confusion():
    if os.path.exists(CONFUSION_PATH):
        return pd.read_csv(CONFUSION_PATH, index_col=0)
    return pd.DataFrame()


@st.cache_data
def load_report():
    if os.path.exists(REPORT_PATH):
        return pd.read_csv(REPORT_PATH, index_col=0)
    return pd.DataFrame()


@st.cache_data
def load_importance():
    if os.path.exists(IMPORTANCE_PATH):
        return pd.read_csv(IMPORTANCE_PATH)
    return pd.DataFrame()


# Check files

if not os.path.exists(MODEL_PATH):
    st.error("ML model not found. Please run train_model.py first.")
    st.stop()

if not os.path.exists(DATA_PATH):
    st.error("Dataset not found. Check data/water_potability.csv.")
    st.stop()


try:
    model = load_model()
    df = load_dataset()
    comparison_df = load_comparison()
    confusion_df = load_confusion()
    report_df = load_report()
    importance_df = load_importance()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# Check required columns

missing_columns = [
    column for column in FEATURES
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()


# ============================================================
# 6. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">💧 AquaSentinel AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Water Quality Monitoring, Analysis '
    'and Contamination Risk Prediction System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="info-box">
<b>About AquaSentinel AI</b><br><br>
AquaSentinel AI is an educational machine-learning prototype
that analyzes water-quality parameters and estimates water
potability. It supports UN Sustainable Development Goal 6:
Clean Water and Sanitation.
</div>
""", unsafe_allow_html=True)


# ============================================================
# 7. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "💧 Water Prediction",
    "📊 Water Quality Insights",
    "🤖 Model Comparison",
    "💬 AquaAssist Chatbot"
])


# ============================================================
# TAB 1: WATER PREDICTION
# ============================================================

with tab1:

    st.header("Water Potability Prediction")

    st.write(
        "Enter the nine water-quality measurements below "
        "to obtain a machine-learning prediction."
    )

    defaults = df[FEATURES].median(numeric_only=True)

    with st.form("water_prediction_form"):

        st.subheader("Enter Water Quality Parameters")

        col1, col2, col3 = st.columns(3)

        with col1:

            ph = st.number_input(
                "pH",
                min_value=0.0,
                max_value=14.0,
                value=float(defaults["ph"]),
                step=0.1
            )

            hardness = st.number_input(
                "Hardness",
                min_value=0.0,
                value=float(defaults["Hardness"]),
                step=1.0
            )

            solids = st.number_input(
                "Solids",
                min_value=0.0,
                value=float(defaults["Solids"]),
                step=10.0
            )

        with col2:

            chloramines = st.number_input(
                "Chloramines",
                min_value=0.0,
                value=float(defaults["Chloramines"]),
                step=0.1
            )

            sulfate = st.number_input(
                "Sulfate",
                min_value=0.0,
                value=float(defaults["Sulfate"]),
                step=1.0
            )

            conductivity = st.number_input(
                "Conductivity",
                min_value=0.0,
                value=float(defaults["Conductivity"]),
                step=1.0
            )

        with col3:

            organic_carbon = st.number_input(
                "Organic Carbon",
                min_value=0.0,
                value=float(defaults["Organic_carbon"]),
                step=0.1
            )

            trihalomethanes = st.number_input(
                "Trihalomethanes",
                min_value=0.0,
                value=float(defaults["Trihalomethanes"]),
                step=0.1
            )

            turbidity = st.number_input(
                "Turbidity",
                min_value=0.0,
                value=float(defaults["Turbidity"]),
                step=0.1
            )

        submitted = st.form_submit_button(
            "Predict Water Quality",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame(
            [[
                ph,
                hardness,
                solids,
                chloramines,
                sulfate,
                conductivity,
                organic_carbon,
                trihalomethanes,
                turbidity
            ]],
            columns=FEATURES
        )

        try:

            prediction = model.predict(input_data)[0]

            st.divider()
            st.subheader("Prediction Result")

            if int(prediction) == 1:
                st.success("The model predicts: POTABLE")
            else:
                st.error("The model predicts: NON-POTABLE")

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                class_labels = model.classes_

                probability_data = pd.DataFrame({
                    "Prediction Class": [
                        str(label) for label in class_labels
                    ],
                    "Estimated Probability (%)": [
                        round(float(value) * 100, 2)
                        for value in probabilities
                    ]
                })

                st.write("Model-estimated probabilities:")

                st.dataframe(
                    probability_data,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

        st.markdown("""
        <div class="warning-box">
        <b>Important Safety Notice</b><br><br>
        This is an experimental machine-learning prediction.
        It is not a certified drinking-water safety assessment.
        Do not rely on this result alone to decide whether water
        is safe to drink. Confirm water quality through
        appropriate laboratory testing.
        </div>
        """, unsafe_allow_html=True)
        # ============================================================
# TAB 2: WATER QUALITY INSIGHTS
# ============================================================

with tab2:

    st.header("Water Quality Insights")

    st.write(
        "Explore the dataset and understand the distribution "
        "of water-quality measurements."
    )

    # DATASET METRICS

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Records",
            f"{len(df):,}"
        )

    with col2:
        st.metric(
            "Total Parameters",
            len(FEATURES)
        )

    with col3:
        st.metric(
            "Missing Values",
            f"{int(df[FEATURES].isnull().sum().sum()):,}"
        )

    st.divider()

    # POTABILITY DISTRIBUTION

    st.subheader("Water Potability Distribution")

    if "Potability" in df.columns:

        potability_counts = (
            df["Potability"]
            .map({
                0: "Non-Potable",
                1: "Potable"
            })
            .value_counts()
        )

        st.bar_chart(potability_counts)

        st.caption(
            "Dataset labels: 0 = Non-Potable, 1 = Potable"
        )

    st.divider()

    # PARAMETER ANALYSIS

    st.subheader("Parameter Analysis")

    selected_parameter = st.selectbox(
        "Select a water-quality parameter",
        FEATURES
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    fig.patch.set_facecolor("#102d43")
    ax.set_facecolor("#153b56")

    sns.histplot(
        df[selected_parameter].dropna(),
        kde=True,
        ax=ax,
        color="#35c6f4"
    )

    ax.set_title(
        f"Distribution of {selected_parameter}",
        color="#55d6ff"
    )

    ax.set_xlabel(selected_parameter, color="#eaf6ff")
    ax.set_ylabel("Frequency", color="#eaf6ff")

    ax.tick_params(colors="#eaf6ff")

    for spine in ax.spines.values():
        spine.set_color("#3686a8")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # CORRELATION HEATMAP

    st.subheader("Water Quality Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10, 7))

    fig.patch.set_facecolor("#102d43")
    ax.set_facecolor("#153b56")

    sns.heatmap(
        df[FEATURES + ["Potability"]].corr(),
        annot=True,
        cmap="YlGnBu",
        fmt=".2f",
        ax=ax,
        linewidths=0.5
    )

    ax.tick_params(colors="#eaf6ff")

    ax.set_title(
        "Correlation Between Water Quality Parameters",
        color="#55d6ff"
    )

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # MISSING VALUES

    st.subheader("Missing Values Analysis")

    missing_values = df[FEATURES].isnull().sum()

    fig, ax = plt.subplots(figsize=(10, 4))

    fig.patch.set_facecolor("#102d43")
    ax.set_facecolor("#153b56")

    missing_values.plot(
        kind="bar",
        ax=ax,
        color="#35c6f4"
    )

    ax.set_title(
        "Missing Values Per Parameter",
        color="#55d6ff"
    )

    ax.set_xlabel("Parameters", color="#eaf6ff")
    ax.set_ylabel("Missing Values", color="#eaf6ff")

    ax.tick_params(colors="#eaf6ff")

    for spine in ax.spines.values():
        spine.set_color("#3686a8")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # DATASET PREVIEW

    st.subheader("Dataset Preview")

    styled_df = (
        df.head(10).style
        .set_properties(**{
            "background-color": "#153b56",
            "color": "#eaf6ff",
            "border-color": "#28769a"
        })
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#087ca7"),
                    ("color", "#ffffff")
                ]
            }
        ])
    )

    st.dataframe(
        styled_df,
        use_container_width=True,
        hide_index=True
    )
    # ============================================================
# TAB 3: MODEL COMPARISON
# ============================================================

with tab3:

    st.header("Machine Learning Model Comparison")

    st.write(
        "Compare the performance of different machine-learning "
        "algorithms evaluated for this project."
    )

    if not comparison_df.empty:

        st.subheader("Model Performance Table")

        styled_comparison = (
            comparison_df.style
            .set_properties(**{
                "background-color": "#153b56",
                "color": "#eaf6ff",
                "border-color": "#28769a"
            })
            .set_table_styles([
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#087ca7"),
                        ("color", "#ffffff")
                    ]
                }
            ])
        )

        st.dataframe(
            styled_comparison,
            use_container_width=True,
            hide_index=True
        )

        # IDENTIFY COLUMNS

        lower_columns = {
            column.lower().replace(" ", "_"): column
            for column in comparison_df.columns
        }

        accuracy_column = next(
            (
                lower_columns[key]
                for key in ["accuracy", "accuracy_score"]
                if key in lower_columns
            ),
            None
        )

        macro_column = next(
            (
                lower_columns[key]
                for key in ["macro_f1", "macro_f1_score"]
                if key in lower_columns
            ),
            None
        )

        model_column = next(
            (
                column
                for column in comparison_df.columns
                if column.lower() in [
                    "model",
                    "algorithm",
                    "classifier"
                ]
            ),
            comparison_df.columns[0]
        )

        if accuracy_column:

            st.subheader("Accuracy Comparison")

            st.bar_chart(
                comparison_df.set_index(model_column)[
                    [accuracy_column]
                ]
            )

        if macro_column:

            st.subheader("Macro F1 Score Comparison")

            st.bar_chart(
                comparison_df.set_index(model_column)[
                    [macro_column]
                ]
            )

        st.info(
            "Model performance is based on evaluation metrics "
            "generated during model training."
        )

    else:

        st.warning(
            "Model comparison file not found. "
            "Run train_model.py to generate it."
        )

    st.divider()

    st.subheader("Selected Model")

    st.write(
        "Random Forest was selected during model evaluation "
        "based on the project's macro F1 comparison."
    )

    st.warning(
        "The selected model has limitations, including relatively "
        "low recall for the potable class. Predictions should be "
        "treated as preliminary screening estimates, not "
        "reliable drinking-water safety decisions."
    )

    # ========================================================
    # ADVANCED MODEL EVALUATION
    # ========================================================

    st.divider()
    st.header("Advanced Model Evaluation")

    # 1. Confusion Matrix
    st.subheader("1. Confusion Matrix")

    if not confusion_df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        fig.patch.set_facecolor("#102d43")
        ax.set_facecolor("#153b56")

        sns.heatmap(
            confusion_df,
            annot=True,
            fmt="d",
            cmap=sns.color_palette(
                ["#153b56", "#087ca7", "#35c6f4"],
                as_cmap=True
            ),
            linewidths=2,
            linecolor="#3686a8",
            cbar=False,
            annot_kws={
                "size": 14,
                "weight": "bold",
                "color": "#ffffff"
            },
            ax=ax
        )

        ax.set_title(
            "Actual vs Predicted Water Potability",
            color="#55d6ff",
            fontsize=15,
            pad=15
        )
        ax.set_xlabel("Predicted Class", color="#eaf6ff")
        ax.set_ylabel("Actual Class", color="#eaf6ff")
        ax.tick_params(colors="#eaf6ff")
        for spine in ax.spines.values():
            spine.set_color("#3686a8")

        st.pyplot(fig)
        plt.close(fig)
        st.caption("Class 0 = Non-Potable | Class 1 = Potable")
        st.info(
            "The confusion matrix shows how many samples were "
            "classified correctly and incorrectly."
        )
    else:
        st.warning(
            "Confusion matrix not found. Run train_model.py first."
        )

    # 2. Feature Importance
    st.divider()
    st.subheader("2. Water Quality Feature Importance")

    if not importance_df.empty:
        importance_sorted = importance_df.sort_values(
            by="Importance",
            ascending=True
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor("#102d43")
        ax.set_facecolor("#153b56")

        ax.barh(
            importance_sorted["Parameter"],
            importance_sorted["Importance"],
            color="#35c6f4",
            edgecolor="#55d6ff"
        )
        ax.set_title(
            "Importance of Water Quality Parameters",
            color="#55d6ff",
            fontsize=15,
            pad=15
        )
        ax.set_xlabel("Feature Importance", color="#eaf6ff")
        ax.set_ylabel("Water Parameters", color="#eaf6ff")
        ax.tick_params(colors="#eaf6ff")
        for spine in ax.spines.values():
            spine.set_color("#3686a8")

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Higher importance means the feature contributed more "
            "to this selected model's predictions. These scores "
            "do not establish cause and effect."
        )

        styled_importance = importance_df.style.format({
            "Importance": "{:.4f}"
        }).set_properties(**{
            "background-color": "#153b56",
            "color": "#eaf6ff",
            "border-color": "#28769a"
        }).set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#087ca7"),
                    ("color", "#ffffff")
                ]
            }
        ])

        st.dataframe(
            styled_importance,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning(
            "Feature importance file not found. Run train_model.py first."
        )

    # 3. Detailed Classification Evaluation
    st.divider()
    st.subheader("3. Detailed Classification Evaluation")

    if not report_df.empty:
        numeric_report_columns = report_df.select_dtypes(
            include="number"
        ).columns

        styled_report = report_df.style.format({
            column: "{:.3f}" for column in numeric_report_columns
        }).set_properties(**{
            "background-color": "#153b56",
            "color": "#eaf6ff",
            "border-color": "#28769a"
        }).set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#087ca7"),
                    ("color", "#ffffff")
                ]
            }
        ])

        st.dataframe(
            styled_report,
            use_container_width=True
        )

        st.info(
            "Precision measures how many positive predictions were "
            "correct. Recall measures how many actual positive samples "
            "were identified. F1-score balances precision and recall. "
            "Support is the number of actual samples in each class."
        )
    else:
        st.warning(
            "Classification report not found. Run train_model.py first."
        )


# ============================================================
# TAB 4: AQUAASSIST CHATBOT
# ============================================================

with tab4:

    st.header("💬 AquaAssist - AI Water Quality Assistant")

    st.write(
        "Have questions about water quality, contamination, "
        "water testing or conservation? Chat with AquaAssist."
    )

    st.markdown("""
    <div class="info-box">
    <b>Meet AquaAssist!</b><br><br>
    AquaAssist is the conversational AI assistant of
    AquaSentinel AI. It provides educational information
    about water quality and supports Clean Water and Sanitation.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Chat with AquaAssist")

    components.iframe(
        CHATBOT_URL,
        height=650,
        scrolling=True
    )

    st.caption(
        "AquaAssist is an educational chatbot. Its answers are "
        "not a substitute for professional water-quality testing."
    )


# ============================================================
# 8. FOOTER
# ============================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#9ecce0;
    padding:20px;
">
    <h3 style="color:#55d6ff;">AquaSentinel AI</h3>
    AI-Powered Water Quality Monitoring and Analysis<br>
    Supporting UN Sustainable Development Goal 6:
    Clean Water and Sanitation
</div>
""", unsafe_allow_html=True)