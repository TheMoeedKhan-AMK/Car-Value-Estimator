
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CarValue | Used Car Price Estimator",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "car_price_model.pkl"


# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
    .stApp {
        background-color: #0b1220;
        color: #f1f5f9;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: #f8fafc;
    }

    p, label {
        color: #cbd5e1;
    }

    [data-testid="stSidebar"] {
        background-color: #111c30;
        border-right: 1px solid #26354d;
    }

    div[data-testid="stForm"] {
        background-color: #111c30;
        padding: 25px;
        border: 1px solid #26354d;
        border-radius: 14px;
    }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background-color: #2563eb;
        color: white;
        border: none;
        border-radius: 9px;
        min-height: 3rem;
        font-weight: 600;
        width: 100%;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #1d4ed8;
        color: white;
        border: none;
    }

    .hero {
        background: linear-gradient(120deg, #172b4d, #10213b);
        border: 1px solid #2c4263;
        border-radius: 18px;
        padding: 30px;
        margin-bottom: 25px;
    }

    .hero-title {
        font-size: 2.5rem;
        font-weight: 750;
        color: #ffffff;
        margin-bottom: 5px;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        color: #bfdbfe;
    }

    .result-card {
        background: linear-gradient(120deg, #102c36, #123b42);
        border: 1px solid #247b78;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        margin-top: 20px;
    }

    .result-label {
        color: #a7f3d0;
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }

    .result-price {
        color: #ffffff;
        font-size: 2.7rem;
        font-weight: 750;
        margin: 8px 0;
    }

    .muted {
        color: #94a3b8;
        font-size: 0.85rem;
    }

    hr {
        border-color: #26354d;
    }

    [data-testid="stMetric"] {
        background-color: #111c30;
        border: 1px solid #26354d;
        padding: 16px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Model file not found. Please place "
        "car_price_model.pkl in the project folder."
    )
    st.stop()


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:
    st.title("🚘 CarValue")
    st.caption("MACHINE LEARNING PROJECT")

    st.divider()

    st.subheader("About CarValue")

    st.write(
        "CarValue estimates used car prices using "
        "a trained Linear Regression model."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm:** Linear Regression")
    st.write("**Test R²:** 82.67%")
    st.write("**Cross-validation R²:** 78.89%")
    st.write("**Cross-validation MAE:** 2,162.47")

    st.divider()

    st.caption(
        "Predictions are estimates based on the "
        "training dataset and are not guaranteed "
        "market valuations."
    )


# ==========================================
# 5. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-title">CarValue</div>
    <div class="hero-subtitle">
        Used Car Price Estimator
    </div>
    <p style="color:#dbeafe; margin-top:15px;">
        Discover an estimated vehicle price using
        machine learning and vehicle specifications.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 6. INPUT FORM
# ==========================================

st.header("Vehicle Specifications")

st.write(
    "Enter the details below to generate an estimated price."
)

with st.form("car_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        enginesize = st.number_input(
            "Engine Size",
            min_value=61,
            max_value=326,
            value=130,
            help="Dataset range: 61–326"
        )

        horsepower = st.number_input(
            "Horsepower",
            min_value=48,
            max_value=288,
            value=100,
            help="Dataset range: 48–288"
        )

        carwidth = st.number_input(
            "Car Width",
            min_value=60.3,
            max_value=72.3,
            value=65.0,
            step=0.1,
            help="Dataset range: 60.3–72.3"
        )

    with col2:
        drivewheel = st.selectbox(
            "Drive Wheel",
            ["FWD", "RWD", "4WD"]
        )

        doornumber = st.selectbox(
            "Number of Doors",
            ["Four", "Two"]
        )

        st.info(
            "Select the vehicle specifications "
            "to estimate its price."
        )

    submitted = st.form_submit_button(
        "Estimate Car Price"
    )


# ==========================================
# 7. GENERATE PREDICTION
# ==========================================

if submitted:

    # Convert categories into model features
    fwd = drivewheel == "FWD"
    rwd = drivewheel == "RWD"
    four = doornumber == "Four"

    input_data = pd.DataFrame([{
        "enginesize": enginesize,
        "horsepower": horsepower,
        "carwidth": carwidth,
        "fwd": fwd,
        "rwd": rwd,
        "four": four
    }])

    # Preserve the exact model feature order
    input_data = input_data[model.feature_names_in_]

    prediction = model.predict(input_data)[0]

    st.divider()

    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">
            Estimated Car Price
        </div>
        <div class="result-price">
            {prediction:,.2f}
        </div>
        <div style="color:#a7f3d0;">
            Prediction generated successfully
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Price is displayed in the original dataset's "
        "price units. It is an estimate, not a guaranteed "
        "market value."
    )

    with st.expander("View submitted specifications"):
        st.dataframe(
            input_data,
            use_container_width=True
        )


# ==========================================
# 8. MODEL PERFORMANCE
# ==========================================

st.divider()

st.header("Model Performance")

st.write(
    "Our Linear Regression model was evaluated "
    "using a held-out test split and 5-Fold "
    "Cross-Validation."
)

m1, m2, m3 = st.columns(3)

m1.metric("Test R² Score", "82.67%")
m2.metric("CV Average R²", "78.89%")
m3.metric("CV Average MAE", "2,162.47")

st.caption(
    "Cross-validation results are averages across "
    "five validation folds. MAE is expressed in "
    "the dataset's original price units."
)


# ==========================================
# 9. PROJECT INFORMATION
# ==========================================

with st.expander("About This Project"):

    st.write("""
    **CarValue – Used Car Price Prediction**

    This project uses a Linear Regression model to
    estimate used car prices based on selected
    vehicle specifications.

    **Technologies used:**
    - Python
    - Pandas and NumPy
    - Matplotlib and Seaborn
    - Scikit-learn
    - Streamlit
    - Joblib

    **Machine Learning workflow:**
    - Data cleaning and exploratory data analysis
    - Feature engineering and selection
    - Linear Regression model training
    - Model evaluation and 5-Fold Cross-Validation
    - Model serialization and interactive deployment
    """)

st.divider()

st.markdown(
    "<p class='muted' style='text-align:center;'>"
    "CarValue | Built with Python and Streamlit"
    "</p>",
    unsafe_allow_html=True
)
