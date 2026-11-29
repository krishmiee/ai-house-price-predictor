
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="NestInsight",
    page_icon="🏡",
    layout="centered"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f8f5f0;
}

h1 {
    color: #725746;
    text-align: center;
    font-size: 42px;
}

.subtitle {
    text-align: center;
    color: #8b7765;
    font-size: 17px;
    margin-bottom: 30px;
}

.stButton > button {
    background-color: #98765b;
    color: white;
    border-radius: 10px;
    border: none;
    height: 45px;
    width: 100%;
    font-size: 17px;
}

.stButton > button:hover {
    background-color: #725746;
    color: white;
}

.result-box {
    background-color: #eee5da;
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    margin-top: 25px;
}

.result-heading {
    color: #725746;
    font-size: 17px;
    font-weight: bold;
}

.result-value {
    color: #60442f;
    font-size: 30px;
    font-weight: bold;
    margin-top: 8px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- WEBSITE HEADING ----------------

st.title("🏡 NestInsight")

st.markdown(
    '<div class="subtitle">Smart Living. Intelligent Pricing.</div>',
    unsafe_allow_html=True
)

st.write("### Enter Your Property Details")

# ---------------- LOAD DATASET ----------------

@st.cache_resource
def train_model():

    file_path = Path(__file__).parent / "house_price_dataset.xlsx"

    if not file_path.exists():
        raise FileNotFoundError("Dataset file not found.")

    df = pd.read_excel(file_path, engine="openpyxl")

    required_columns = [
        "Area sqFt",
        "Bedrooms",
        "Bathrooms",
        "Balconies",
        "INR PRICE"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError("Required dataset columns are missing.")

    df = df[required_columns].copy()

    for column in required_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna()
    df = df[(df["Area sqFt"] > 0) & (df["INR PRICE"] > 0)]

    X = df[[
        "Area sqFt",
        "Bedrooms",
        "Bathrooms",
        "Balconies"
    ]]

    y = df["INR PRICE"]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    return model


# ---------------- PROPERTY INPUTS ----------------

col1, col2 = st.columns(2)

with col1:
    area = st.number_input(
        "Area (sq ft)",
        min_value=100,
        max_value=100000,
        value=1000,
        step=100
    )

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

# ---------------- PREDICTION ----------------

if st.button("Predict House Price"):

    try:
        model = train_model()

        input_data = pd.DataFrame([{
            "Area sqFt": area,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Balconies": balconies
        }])

        prediction = model.predict(input_data)[0]

        st.markdown(
            f"""
            <div class="result-box">
                <div class="result-heading">
                    YOUR ESTIMATED HOUSE PRICE
                </div>
                <div class="result-value">
                    ₹{prediction:,.0f}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    except FileNotFoundError:
        st.error(
            "Dataset file not found. Please check that "
            "house_price_dataset.xlsx is uploaded to GitHub."
        )

    except Exception:
        st.error(
            "Something went wrong while predicting. "
            "Please check your dataset and try again."
        )

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "<p style='text-align:center; color:#98765b;'>"
    "NestInsight | AI-Powered House Price Prediction"
    "</p>",
    unsafe_allow_html=True
)
