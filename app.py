
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="NestInsight | AI House Price Predictor",
    page_icon="🏡",
    layout="centered"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f5f8f5, #edf3ef);
}

.main .block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    text-align: center;
    padding: 28px 15px;
    background: #ffffff;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #244b3b;
    font-size: 42px;
    margin-bottom: 5px;
}

.hero p {
    color: #718278;
    font-size: 15px;
}

.section-title {
    color: #244b3b;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

div.stButton > button {
    width: 100%;
    background-color: #315c49;
    color: white;
    border-radius: 12px;
    height: 52px;
    font-size: 17px;
    font-weight: 600;
    border: none;
}

div.stButton > button:hover {
    background-color: #244735;
    color: white;
}

.result-box {
    background: white;
    border: 1px solid #dce8df;
    border-radius: 16px;
    padding: 23px;
    text-align: center;
    margin-top: 10px;
}

.result-label {
    color: #718278;
    font-size: 14px;
}

.result-price {
    color: #244b3b;
    font-size: 34px;
    font-weight: bold;
    margin-top: 8px;
}

.footer {
    text-align: center;
    color: #87958c;
    font-size: 12px;
    padding: 25px 0;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD TRAINED MODEL ----------------

MODEL_PATH = Path(__file__).parent / "house_price_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🏡 NestInsight</h1>
    <p>Smart Living. Intelligent Pricing.</p>
    <p>AI-Powered House Price Prediction</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="section-title">Enter Your Property Details</div>',
    unsafe_allow_html=True
)

st.write("Fill in the details below to estimate your property's price.")

# ---------------- INPUT SECTION ----------------

with st.form("house_prediction_form"):

    area = st.number_input(
        "Area (sq.ft)",
        min_value=1.0,
        value=1200.0,
        step=50.0
    )

    col1, col2 = st.columns(2)

    with col1:
        bedrooms = st.number_input(
            "Bedrooms",
            min_value=1,
            max_value=20,
            value=2,
            step=1
        )

    with col2:
        bathrooms = st.number_input(
            "Bathrooms",
            min_value=1,
            max_value=20,
            value=2,
            step=1
        )

    balconies = st.number_input(
        "Balconies",
        min_value=0,
        max_value=20,
        value=1,
        step=1
    )

    predict_clicked = st.form_submit_button(
        "Predict House Price"
    )

# ---------------- EMPTY OUTPUT BOX ----------------

st.markdown(
    '<div class="section-title">Predicted House Price</div>',
    unsafe_allow_html=True
)

output_box = st.empty()

# Initially empty. The actual prediction appears after submission.
if "predicted_price" not in st.session_state:
    st.session_state.predicted_price = None

if st.session_state.predicted_price is None:
    output_box.markdown("""
    <div class="result-box">
        <div class="result-label">
            Your predicted house price will appear here
        </div>
    </div>
    """, unsafe_allow_html=True)

# ---------------- PREDICTION ----------------

if predict_clicked:

    st.session_state.predicted_price = None

    if area <= 0:
        st.error("Please enter a valid property area.")

    else:
        try:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    "house_price_model.pkl was not found. "
                    "Please upload it to the same folder as app.py."
                )

            model = load_model()

            input_data = pd.DataFrame(
                [[area, bedrooms, bathrooms, balconies]],
                columns=[
                    "Area sqFt",
                    "Bedrooms",
                    "Bathrooms",
                    "Balconies"
                ]
            )

            prediction = model.predict(input_data)

            predicted_price = float(prediction[0])

            if predicted_price < 0:
                raise ValueError(
                    "The model returned an invalid negative price."
                )

            st.session_state.predicted_price = predicted_price

            formatted_price = (
                "₹" + format(round(predicted_price), ",")
            )

            output_box.markdown(f"""
            <div class="result-box">
                <div class="result-label">
                    YOUR ESTIMATED HOUSE PRICE
                </div>
                <div class="result-price">
                    {formatted_price}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.success("House price prediction generated successfully!")

        except FileNotFoundError as e:
            st.error(str(e))

        except Exception as e:
            st.error(
                "Prediction could not be completed. "
                "Please check your model file and feature compatibility."
            )
            st.caption(f"Technical details: {e}")

# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    NestInsight | AI House Price Predictor<br>
    Intelligent Property Estimation
</div>
""", unsafe_allow_html=True)
