import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

df = pd.read_csv("data/day.csv")
df["day_of_year"] = pd.to_datetime(df["dteday"], dayfirst=True).dt.dayofyear
numeric = ["day_of_year", "yr", "mnth", "holiday", "workingday", "temp", "atemp", "hum", "windspeed"]
categorical = ["season", "weekday", "weathersit"]
X, y = df[numeric + categorical], df["cnt"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pre = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
])
pipe = Pipeline([("pre", pre), ("model", LinearRegression())]).fit(X_train, y_train)
pred = pipe.predict(X_test)
print("R2:", r2_score(y_test, pred))
print("MAE:", mean_absolute_error(y_test, pred))
print("RMSE:", mean_squared_error(y_test, pred) ** 0.5)
