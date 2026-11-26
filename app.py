
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

# ==========================================
# NESTINSIGHT - AI HOUSE PRICE PREDICTOR
# ==========================================

st.set_page_config(
    page_title="NestInsight | House Price Predictor",
    page_icon="🏡",
    layout="centered"
)

# ==========================================
# FILE AND MODEL SETTINGS
# ==========================================

DATA_PATH = Path(__file__).parent / "house_price_dataset.xlsx"

FEATURES = [
    "Area sqFt",
    "Bedrooms",
    "Bathrooms",
    "Balconies"
]

TARGET = "INR PRICE"

# ==========================================
# TRAIN MODEL FROM EXCEL DATASET
# ==========================================

@st.cache_resource
def train_model(file_path):

    data = pd.read_excel(file_path, engine="openpyxl")

    data.columns = data.columns.astype(str).str.strip()

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing dataset columns: "
            + ", ".join(missing_columns)
        )

    data = data[required_columns].copy()

    for column in required_columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data = data.dropna(subset=required_columns)

    data = data[
        (data["Area sqFt"] > 0) &
        (data["Bedrooms"] > 0) &
        (data["Bathrooms"] > 0) &
        (data["Balconies"] >= 0) &
        (data["INR PRICE"] > 0)
    ]

    if len(data) < 5:
        raise ValueError(
            "The dataset needs at least 5 valid records."
        )

    X = data[FEATURES]
    y = data[TARGET]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=1
    )

    model.fit(X, y)

    return model, len(data)


# ==========================================
# LOAD MODEL
# ==========================================

try:
    with st.spinner("Preparing your AI prediction model..."):
        model, total_records = train_model(str(DATA_PATH))

except Exception as error:
    st.error("Unable to prepare the prediction model.")
    st.error(str(error))
    st.stop()


# ==========================================
# CUSTOM WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #f5f8f5,
        #edf3ef
    );
}

.main .block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: white;
    padding: 30px 20px;
    border-radius: 20px;
    text-align: center;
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
    margin-top: 20px;
    margin-bottom: 12px;
}

div.stButton > button {
    width: 100%;
    background: #315c49;
    color: white;
    border-radius: 12px;
    height: 52px;
    font-size: 17px;
    font-weight: 600;
    border: none;
}

div.stButton > button:hover {
    background: #244735;
    color: white;
}

.result-box {
    background: white;
    border: 1px solid #dce8df;
    border-radius: 16px;
    padding: 25px;
    text-align: center;
    min-height: 75px;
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
    margin-top: 10px;
}

.footer {
    text-align: center;
    color: #87958c;
    font-size: 12px;
    padding: 25px 0;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# WEBSITE HEADER
# ==========================================

st.markdown("""
<div class="hero">

    <h1>🏡 NestInsight</h1>

    <p>Smart Living. Intelligent Pricing.</p>

    <p>AI-Powered House Price Prediction</p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# PROPERTY INPUT SECTION
# ==========================================

st.markdown(
    '<div class="section-title">Enter Your Property Details</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter your property information below "
    "to estimate its price."
)

with st.form("house_prediction_form"):

    area = st.number_input(
        "Area (sq.ft)",
        min_value=1.0,
        max_value=100000.0,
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


# ==========================================
# OUTPUT BOX
# ==========================================

st.markdown(
    '<div class="section-title">Predicted House Price</div>',
    unsafe_allow_html=True
)

output_box = st.empty()

if not predict_clicked:

    output_box.markdown("""
    <div class="result-box">
        <div class="result-label">
            Your predicted price will appear here
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# GENERATE PREDICTION
# ==========================================

if predict_clicked:

    try:

        input_data = pd.DataFrame(
            [[area, bedrooms, bathrooms, balconies]],
            columns=FEATURES
        )

        prediction = float(
            model.predict(input_data)[0]
        )

        if prediction <= 0:
            raise ValueError(
                "The model generated an invalid price."
            )

        formatted_price = (
            "₹" + format(round(prediction), ",")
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

        st.success(
            "Your house price prediction is ready!"
        )

    except Exception as error:

        st.error("Prediction could not be generated.")
        st.caption(str(error))


# ==========================================
# MODEL INFORMATION
# ==========================================

if total_records < 100:
    st.warning(
        f"The current dataset contains only "
        f"{total_records} valid records. "
        "Predictions are experimental and may not "
        "generalize accurately to real properties."
    )

st.caption(
    f"AI model trained using {total_records:,} dataset records."
)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">

    NestInsight | AI House Price Predictor

    <br>

    Intelligent Property Estimation

</div>
""", unsafe_allow_html=True)
