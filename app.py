import streamlit as st
import pandas as pd
import sqlite3
from main import train_model, run_pipeline

st.title("🔥 Geopolitical Risk Dashboard")

# قراءة البيانات من DB
conn = sqlite3.connect("risk.db")
df = pd.read_sql("SELECT * FROM daily_data", conn)

# تدريب الموديل
model = train_model(df)

# عرض البيانات
st.subheader("📊 Data Preview")
st.write(df.tail())

# رسم البيانات
st.subheader("📈 Risk & Sentiment Over Time")
st.line_chart(df.set_index("date")[['risk_score','sentiment']])

# Prediction Section
st.subheader("🤖 Predict Risk")
risk = st.slider("Risk Score", 0, 20, 5)
oil = st.slider("Oil Price", 50, 150, 100)
sent = st.slider("Sentiment", -1.0, 1.0, 0.0)

if st.button("Predict"):
    input_data = pd.DataFrame([[risk, oil, sent]], columns=["risk_score","oil_price","sentiment"])
    prediction = model.predict(input_data)

    if prediction[0] == 0:
        st.success("Calm 🟢")
    elif prediction[0] == 1:
        st.warning("Escalation 🟠")
    else:
        st.error("War 🔴")

# Update Data Button
if st.button("🔄 Update Data"):
    run_pipeline()
    st.success("Data Updated!")

# ----------- RUN PROJECT -----------
if __name__ == "__main__":
    run_pipeline()
