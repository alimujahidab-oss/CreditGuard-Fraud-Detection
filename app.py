import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

st.set_page_config(page_title="CreditGuard AI", page_icon="🛡️", layout="centered")
st.markdown("""
<style>
.stApp {background:#0b1220;color:#eef4ff}
.block-container {max-width:900px;padding-top:2rem}
h1,h2,h3,p,label {color:#eef4ff !important}
div[data-testid="stMetric"] {background:#13223a;padding:14px;border:1px solid #2a3c59;border-radius:12px}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ CreditGuard AI")
st.subheader("Credit Card Fraud Detection")
st.write("Upload the original Kaggle creditcard.csv dataset, then enter a transaction ID to inspect its prediction.")

uploaded = st.file_uploader("Upload creditcard.csv", type=["csv"])

@st.cache_resource(show_spinner="Training the Random Forest model on the complete dataset...")
def train_pipeline(csv_bytes):
    original = pd.read_csv(BytesIO(csv_bytes))
    expected = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    if list(original.columns) != expected:
        raise ValueError("Please upload the original creditcard.csv with Time, V1–V28, Amount, and Class columns.")
    if original.empty or not set(original["Class"].dropna().unique()).issubset({0, 1}):
        raise ValueError("The CSV is empty or its Class column is invalid.")
    clean = original.drop_duplicates()
    X, y = clean.drop(columns=["Class"]), clean["Class"].astype("int8")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=20, max_depth=12,
        class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1 Score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, prob),
        "PR-AUC": average_precision_score(y_test, prob),
    }
    train_ids, test_ids = set(X_train.index), set(X_test.index)
    fraud_test_ids = original.index[(original["Class"] == 1) & original.index.isin(test_ids)].to_numpy()
    return original, model, metrics, train_ids, test_ids, fraud_test_ids, len(clean), int(original.duplicated().sum())

if uploaded is None:
    st.info("Upload the full original dataset to enable transaction lookup.")
    st.caption("The expected dataset contains 284,807 transactions and 31 columns. It is uploaded at runtime, not bundled with this app.")
    st.stop()

try:
    original, model, metrics, train_ids, test_ids, fraud_test_ids, clean_count, duplicate_count = train_pipeline(uploaded.getvalue())
except Exception as exc:
    st.error(f"Could not load or train the model: {exc}")
    st.stop()

st.success(f"Loaded {len(original):,} original transactions; {clean_count:,} unique rows used for training.")
st.caption(f"{duplicate_count:,} duplicate rows were excluded from training.")

with st.expander("Model evaluation", expanded=True):
    cols = st.columns(3)
    for i, (name, value) in enumerate(metrics.items()):
        cols[i % 3].metric(name, f"{value * 100:.2f}%")

st.divider()
st.subheader("Transaction Fraud Checker")
if "transaction_id" not in st.session_state:
    st.session_state.transaction_id = 0

c1, c2 = st.columns([1, 2])
with c1:
    if st.button("🎲 Random Fraud", use_container_width=True):
        if len(fraud_test_ids):
            st.session_state.transaction_id = int(np.random.choice(fraud_test_ids))
            st.session_state.show_result = True
        else:
            st.warning("No fraud examples were found in the test split.")
with c2:
    st.caption("Selects a real fraudulent transaction from the held-out test set.")

tid = st.number_input("Transaction ID (original CSV row number)",
    min_value=0, max_value=len(original)-1, step=1, key="transaction_id")
if st.button("🔎 Check Transaction", type="primary", use_container_width=True):
    st.session_state.show_result = True

if st.session_state.get("show_result", False):
    tid = int(tid)
    row = original.iloc[[tid]]
    prediction = int(model.predict(row.drop(columns=["Class"]))[0])
    probability = float(model.predict_proba(row.drop(columns=["Class"]))[0, 1])
    actual = int(row["Class"].iloc[0])
    split = ("Training set (seen during training)" if tid in train_ids else
             "Test set (unseen during training)" if tid in test_ids else
             "Duplicate row (excluded from training)")
    if prediction:
        st.error(f"Transaction #{tid}: PREDICTED FRAUD")
    else:
        st.success(f"Transaction #{tid}: PREDICTED LEGITIMATE")
    st.metric("Fraud probability", f"{probability * 100:.2f}%")
    st.progress(float(np.clip(probability, 0, 1)))
    st.table(pd.DataFrame({
        "Detail": ["Amount", "Time (seconds)", "Actual label", "Prediction check", "Dataset split"],
        "Value": [f"{float(row['Amount'].iloc[0]):,.2f}",
                  f"{float(row['Time'].iloc[0]):,.0f}",
                  "Fraudulent" if actual else "Legitimate",
                  "Correct" if prediction == actual else "Incorrect", split]
    }).set_index("Detail"))

st.caption("Transaction IDs correspond to original CSV row numbers (starting at 0). Duplicate rows remain searchable but are excluded from model training.")
