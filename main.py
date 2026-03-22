# =============================
# Geopolitical Risk Prediction Project
# Fully Dynamic Version (Oil API + Improved NLP + DB Updates)
# =============================

# ----------- 1. INSTALL REQUIREMENTS -----------
# pip install pandas numpy scikit-learn requests streamlit textblob

# ----------- 2. IMPORT LIBRARIES -----------
import pandas as pd
import requests
import sqlite3
from textblob import TextBlob
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ----------- 3. FETCH NEWS DATA -----------
API_KEY = "10a798edbbd5406ea36c98ef105e381a"

def fetch_news():
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": "Iran war",
        "apiKey": API_KEY,
        "language": "en"
    }
    response = requests.get(url, params=params)
    data = response.json()
    articles = data.get("articles", [])

    news_data = []
    for article in articles:
        news_data.append({
            "title": article["title"],
            "date": article["publishedAt"]
        })

    return pd.DataFrame(news_data)

# ----------- 4. OIL PRICE (REAL API) -----------
def get_oil_price():
    try:
        url = "https://api.coingecko.com/api/v3/simple/price?ids=oil&vs_currencies=usd"
        response = requests.get(url)
        data = response.json()
        price = data.get("oil", {}).get("usd", None)
        if price is None:
            price = 100
        print("Oil Price fetched:", price)
        return price
    except:
        print("Oil Price API failed, using 100")
        return 100

# ----------- 5. FEATURE ENGINEERING -----------
def get_risk_score(text):
    keywords = ["war", "attack", "missile", "strike", "conflict", "bomb", "nuclear", "iran", "tension"]
    score = 0
    for word in keywords:
        if word in text.lower():
            score += 1
    return score

# NLP Sentiment
def get_sentiment(text):
    analysis = TextBlob(text)
    print("Title:", text, "Sentiment:", analysis.sentiment.polarity)
    return analysis.sentiment.polarity

# ----------- 6. PROCESS DATA -----------
def process_data(df):
    df["risk_score"] = df["title"].apply(get_risk_score)
    df["sentiment"] = df["title"].apply(get_sentiment)
    df["date"] = pd.to_datetime(df["date"]).dt.date

    daily = df.groupby("date").agg({
        "risk_score": "sum",
        "sentiment": "mean"
    }).reset_index()

    daily["oil_price"] = get_oil_price()

    # Target
    def label(row):
        if row["risk_score"] > 10:
            return 2
        elif row["risk_score"] > 5:
            return 1
        else:
            return 0

    daily["target"] = daily.apply(label, axis=1)

    return daily

# ----------- 7. SAVE TO DATABASE (only new dates) -----------
def save_to_db(data):
    conn = sqlite3.connect("risk.db")
    try:
        existing_dates = pd.read_sql("SELECT date FROM daily_data", conn)
        new_data = data[~data['date'].isin(existing_dates['date'])]
    except:
        new_data = data
    new_data.to_sql("daily_data", conn, if_exists="append", index=False)
    conn.close()

# ----------- 8. TRAIN MODEL -----------
def train_model(data):
    X = data[["risk_score", "oil_price", "sentiment"]]
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    print("Model Accuracy:", accuracy)

    return model

# ----------- 9. PREDICTION -----------
def predict(model, risk_score, oil_price, sentiment):
    input_data = pd.DataFrame(
        [[risk_score, oil_price, sentiment]],
        columns=["risk_score", "oil_price", "sentiment"]
    )
    return model.predict(input_data)

# ----------- 10. MAIN PIPELINE -----------
def run_pipeline():
    print("Fetching news...")
    news_df = fetch_news()

    print("Processing data...")
    data = process_data(news_df)

    print("Saving to database...")
    save_to_db(data)

    print("Training model...")
    model = train_model(data)

    print("Making prediction...")
    pred = predict(model, 8, 105, 0.2)

    print("Prediction (0=Calm,1=Escalation,2=War):", pred)

    return model, data
