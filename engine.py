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

quantity = user_input["quantity"]
storage_days = user_input["storage_days"]

market = user_input.get("preferred_market", "Nagpur")  # default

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
preds = predict_days(model, market_df, storage_days)

# ==============================
# DECISION LOGIC
# ==============================
best_day = int(np.argmax(preds)) + 1
best_price = preds[best_day - 1]

# Profit calculations
sell_today = today_price * quantity
sell_future = best_price * quantity

# simple storage assumption
storage_cost_per_day = 50
storage_cost = storage_days * storage_cost_per_day

sell_storage = sell_future - storage_cost

best_profit = max(sell_today, sell_storage, sell_future)

# Decision
if best_price > today_price:
    decision = "STORE"
    reason = "Prices rising steadily"
else:
    decision = "SELL"
    reason = "Prices expected to drop"

# ==============================
# FORMAT OUTPUT
# ==============================
output = {
    "history": [
        {"day": -1, "price": round(today_price, 2)}
    ],
    
    "forecast": [
        {"day": i+1, "price": round(p, 2)} 
        for i, p in enumerate(preds)
    ],
    
    "decision": decision,
    "best_day": best_day,
    "reason": reason,
    
    "prices": {
        "today": round(today_price, 2),
        "selected_future": round(best_price, 2)
    },
    
    "profits": {
        "sell_today": round(sell_today, 2),
        "sell_storage": round(sell_storage, 2),
        "sell_future": round(sell_future, 2),
        "best": round(best_profit, 2)
    }
}

# ==============================
# PRINT OUTPUT
# ==============================
print(json.dumps(output, indent=2))



'''
{
  "city": "Mumbai",
  "crop": "Orange",
  "quantity": 25,
  "storage_days": 7,
  "preferred_market": "Mumbai"
}

'''