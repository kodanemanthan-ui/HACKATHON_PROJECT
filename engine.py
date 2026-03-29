import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestRegressor

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv("mandi_data.csv")
df["date"] = pd.to_datetime(df["date"])

# ==============================
# LOAD INPUT
# ==============================
with open("input.json") as f:
    user_input = json.load(f)

market = user_input["city"]
quantity = user_input["quantity"]
days = user_input["days"]

# ==============================
# FEATURE ENGINEERING
# ==============================
def create_features(df):
    df = df.sort_values("date")
    
    df["lag1"] = df["price"].shift(1)
    df["lag3"] = df["price"].rolling(3).mean()
    df["lag7"] = df["price"].rolling(7).mean()
    
    df["day_of_week"] = df["date"].dt.dayofweek
    
    return df.dropna()

# ==============================
# MODEL
# ==============================
def train_model(df):
    features = ["lag1", "lag3", "lag7", "arrival", "rainfall", "temp", "day_of_week"]
    
    X = df[features]
    y = df["price"]
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    return model

# ==============================
# PREDICTION
# ==============================
def predict_days(model, df, days):
    predictions = []
    temp_df = df.copy()
    
    for i in range(days):
        last = temp_df.iloc[-1]
        
        new_row = {
            "lag1": last["price"],
            "lag3": temp_df["price"].tail(3).mean(),
            "lag7": temp_df["price"].tail(7).mean(),
            "arrival": last["arrival"],
            "rainfall": last["rainfall"],
            "temp": last["temp"],
            "day_of_week": (last["day_of_week"] + 1) % 7
        }
        
        pred = model.predict(pd.DataFrame([new_row]))[0]
        predictions.append(pred)
        
        new_row["price"] = pred
        temp_df = pd.concat([temp_df, pd.DataFrame([new_row])], ignore_index=True)
    
    return predictions

# ==============================
# PREP DATA
# ==============================
market_df = df[df["market"] == market].copy()
market_df = create_features(market_df)

model = train_model(market_df)

# ==============================
# CURRENT PRICE
# ==============================
today_price = market_df.iloc[-1]["price"]

# ==============================
# FORECAST
# ==============================
preds = predict_days(model, market_df, days)

# ==============================
# DECISION LOGIC
# ==============================
best_day_index = int(np.argmax(preds))
best_price = preds[best_day_index]

sell_today = today_price * quantity
user_future = preds[-1] * quantity
best_future = best_price * quantity

if best_price > today_price:
    decision_type = "STORE"
    reason = "Prices increasing"
else:
    decision_type = "SELL"
    reason = "Prices expected to drop"

# ==============================
# CHART DATA
# ==============================
chart = []

# Past point
chart.append({
    "day": 0,
    "price": round(today_price, 2),
    "date": "Today",
    "type": "past"
})

# Future points
for i, p in enumerate(preds):
    chart.append({
        "day": i + 1,
        "price": round(p, 2),
        "date": f"Day {i+1}",
        "type": "forecast"
    })

# ==============================
# FINAL OUTPUT
# ==============================
output = {
    "chart": chart,
    
    "decision": {
        "type": decision_type,
        "best_day": f"{best_day_index + 1} days later",
        "reason": reason
    },
    
    "profit": {
        "today": round(sell_today, 2),
        "user": {
            "label": f"After {days} days",
            "value": round(user_future, 2)
        },
        "best": {
            "label": "Best day",
            "value": round(best_future, 2)
        }
    }
}

print(json.dumps(output, indent=2))
