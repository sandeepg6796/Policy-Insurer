# %%
# IMPORT LIBRARIES

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

# %%
# SKLEARN LIBRARIES

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
#%%
df = pd.read_excel(r"C:\Users\sande\Desktop\Policy Insurer\Finance record.xlsx")
# %%
print(df.head())

# %%
print(df.info())

# %%
print(df.isnull().sum())

# %%
print(df.describe())
# %%
df['Date'] = pd.to_datetime(df['Date'])

# %%
df['day'] = df['Date'].dt.day

df['month'] = df['Date'].dt.month

df['year'] = df['Date'].dt.year

df['day_of_week'] = df['Date'].dt.dayofweek
# %%
plt.figure(figsize=(12,6))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.show()
# %%
categorical_columns = [

    'Stakeholder',
    'Insurer',
    'Sahreholding pattern',
    'City',
    'Brokers',
    'Premium',
    'Premium.1',
    'Profitability',
    'Cost ratio',
    'Assets under management',
    'Educational qualifications',
    'People',
    'Policy tenuer ',
    'Gender'

]
#%%
label_encoders = {}

for col in categorical_columns:

    le = LabelEncoder()

    df[col] = le.fit_transform(df[col])

    label_encoders[col] = le
    

y = df['Value Created']

# %%
# FEATURES

X = df[

    [

        'Stakeholder',
        'Insurer',
        'Sahreholding pattern',
        'City',
        'Brokers',
        'Premium',
        'Premium.1',
        'Profitability',
        'Cost ratio',
        'Assets under management',
        'Educational qualifications',
        'People',
        'Policy tenuer ',
        'Gender',
        'Age ',
        'day',
        'month',
        'year',
        'day_of_week',

    ]
]
#%%
target = 'Value Created'
#%%
features = [

    'Stakeholder',
    'Insurer',
    'Sahreholding pattern',
    'City',
    'Brokers',
    'Premium',
    'Premium.1',
    'Profitability',
    'Cost ratio',
    'Assets under management',
    'Educational qualifications',
    'People',
    'Policy tenuer ',
    'Gender',
    'Age ',
    'Year',
    'Month',
    'Day'

]
# %%
X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42

)
# %%
rf = RandomForestRegressor(

    n_estimators=300,

    max_depth=20,

    min_samples_split=5,

    min_samples_leaf=2,

    random_state=42

)

# %%
# TRAIN MODEL

rf.fit(X_train, y_train)

# %%
# PREDICTION

y_pred_rf = rf.predict(X_test)
# %%
# R2 SCORE

r2 = r2_score(y_test, y_pred_rf)

print("R2 Score:", r2)

# %%
# MAE

mae = mean_absolute_error(y_test, y_pred_rf)

print("MAE:", mae)

# %%
# RMSE

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred_rf)
)

print("RMSE:", rmse)
# %%
importance = pd.DataFrame({

    'Feature': X.columns,

    'Importance': rf.feature_importances_

})

# %%
importance = importance.sort_values(

    by='Importance',

    ascending=False

)

# %%
print(importance)

# %%
# FEATURE IMPORTANCE GRAPH

plt.figure(figsize=(12,6))

sns.barplot(

    x='Importance',

    y='Feature',
    
    data=importance

)

plt.title("Feature Importance")

plt.show()
# %%
xgb = XGBRegressor(

    n_estimators=500,

    learning_rate=0.05,

    max_depth=10,

    subsample=0.8,

    colsample_bytree=0.8,

    random_state=42

)

# %%
# TRAIN XGBOOST

xgb.fit(X_train, y_train)

# %%
# PREDICTION

y_pred_xgb = xgb.predict(X_test)
# %%
# XGBOOST SCORE

xgb_r2 = r2_score(

    y_test,

    y_pred_xgb

)

print("XGBoost R2 Score:", xgb_r2)
# %%
result = pd.DataFrame({

    'Actual': y_test,

    'Predicted': y_pred_xgb

})

print(result.head(20))
# %%
import joblib

joblib.dump(label_encoders, "label_encoders.pkl")

joblib.dump(xgb, "finance_model.pkl")

print("Model Saved Successfully")


# %%
