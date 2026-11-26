
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# PAGE SETTINGS
st.set_page_config(
    page_title="NestInsight | House Price Predictor",
    page_icon="🏡",
    layout="centered"
)

# CUSTOM DESIGN
st.markdown("""
<style>
    .main {
        background-color: #faf9f6;
    }
    h1 {
        color: #244b3c;
        text-align: center;
    }
    .stButton button {
        background-color: #244b3c;
        color: white;
        border-radius: 10px;
        height: 48px;
        font-weight: bold;
    }
    [data-testid="stMetric"] {
        background-color: #f0f5f1;
        padding: 20px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# HEADER
st.title("🏡 NestInsight")
st.markdown(
    "<h4 style='text-align:center;'>AI-Powered House Price Prediction</h4>",
    unsafe_allow_html=True
)

st.write(
    "Discover an estimated house price using artificial intelligence. "
    "Enter the property details below to get your prediction."
)

st.divider()


# DATASET FILES
DATA_FILES = [
    Path("house_price_dataset.csv"),
    Path("house_price_dataset.xlsx"),
    Path("house_price_dataset.csv..xlsx")
]


def load_dataset():
    for path in DATA_FILES:
        if path.exists():
            if path.suffix.lower() == ".csv":
                return pd.read_csv(path)
            return pd.read_excel(path)
    return None


def clean_numeric(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = series.astype(str).str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace(r"[^0-9.\-]", "", regex=True)

    return pd.to_numeric(cleaned, errors="coerce")


# LOAD DATA
df = load_dataset()

if df is None:
    st.error("Dataset not found. Please check the repository files.")
    st.stop()

df.columns = [str(c).strip() for c in df.columns]


# AUTOMATIC PRICE COLUMN DETECTION
price_candidates = [
    c for c in df.columns
    if any(word in c.lower() for word in
           ("price", "cost", "amount", "value"))
]

if not price_candidates:
    st.error("House price column could not be identified.")
    st.stop()

target = next(
    (c for c in price_candidates
     if "price_in_lakhs" in c.lower()),
    next(
        (c for c in price_candidates
         if c.strip().lower() == "inr price"),
        price_candidates[0]
    )
)


# IDENTIFY HOUSE FEATURES
feature_cols = []

for col in df.columns:
    if col == target:
        continue

    if any(word in col.lower() for word in
           ("id", "serial", "index", "price", "cost", "amount", "value")):
        continue

    numeric = clean_numeric(df[col])

    if (
        numeric.notna().sum() >= max(3, int(len(df) * 0.5))
        and numeric.nunique(dropna=True) > 1
    ):
        feature_cols.append(col)


if not feature_cols:
    st.error("No usable house features were found.")
    st.stop()


# PREPARE DATA
work = pd.DataFrame({
    col: clean_numeric(df[col])
    for col in feature_cols
})

work[target] = clean_numeric(df[target])

work = work.replace([np.inf, -np.inf], np.nan)
work = work.dropna(subset=[target])
work = work.dropna(axis=1, how="all")

feature_cols = [
    col for col in feature_cols
    if col in work.columns
]

if len(work) < 5 or not feature_cols:
    st.error("Not enough valid dataset records.")
    st.stop()

X = work[feature_cols].copy()
X = X.fillna(X.median(numeric_only=True)).fillna(0)

y = work[target]


# TRAIN RANDOM FOREST MODEL
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    min_samples_leaf=1
)

model.fit(X, y)


# INPUT SECTION
st.subheader("Enter Your House Details")

st.write("Provide the following information about your property.")

values = {}

left, right = st.columns(2)

for i, col in enumerate(feature_cols):

    series = X[col]

    min_value = float(series.min())
    max_value = float(series.max())
    median_value = float(series.median())

    span = max(
        max_value - min_value,
        abs(max_value) * 0.1,
        1.0
    )

    low = min(0.0, min_value) if min_value >= 0 else min_value - span * 0.1
    high = max_value + span * 0.25

    step = (
        1.0
        if all(float(v).is_integer()
               for v in series.dropna().head(50))
        else 0.1
    )

    container = left if i % 2 == 0 else right

    with container:
        values[col] = st.number_input(
            col.replace("_", " ").title(),
            min_value=float(low),
            max_value=float(high),
            value=float(median_value),
            step=float(step)
        )


# PREDICTION BUTTON
st.write("")

if st.button(
    "🏡 Predict House Price",
    type="primary",
    use_container_width=True
):

    input_row = pd.DataFrame(
        [[values[c] for c in feature_cols]],
        columns=feature_cols
    )

    prediction = float(model.predict(input_row)[0])

    # DISPLAY PRICE
    typical_price = float(y.median())

    is_lakhs = (
        "lakh" in target.lower()
        or (
            "inr" in target.lower()
            and typical_price < 100000
        )
    )

    st.divider()

    st.subheader("Your Estimated House Price")

    if is_lakhs:
        st.metric(
            "Predicted Price",
            f"₹ {prediction:,.2f} Lakhs"
        )

        st.caption(
            f"Approximately ₹ {prediction * 100000:,.0f}"
        )

    else:
        st.metric(
            "Predicted Price",
            f"₹ {prediction:,.0f}"
        )

    st.success("Your house price prediction is ready!")

    st.caption(
        "This estimate is generated using a Random Forest "
        "machine-learning model trained on the project's dataset."
    )


# FOOTER
st.divider()

st.markdown(
    "<p style='text-align:center; color:gray;'>"
    "NestInsight | AI House Price Prediction"
    "</p>",
    unsafe_allow_html=True
)

st.caption(
    "Educational prototype. Predictions are estimates "
    "and are not official property valuations."
)
st.subheader("Predicted House Price")
output_box = st.empty()
