"""Day 3 - Task 1: Scikit-Learn Regression"""

# %% [markdown]
# # Day 3 - Task 1: Scikit-Learn Regression
# **Goal:** train a simple linear regression model to predict housing prices and measure MSE metrics.
#
# The data is a synthetic *housing* table (1000 houses, fixed seed) created in the first cells, so the notebook runs offline.
# At the end there is a one-line swap to use the real California Housing dataset if you have internet access.

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

pd.set_option("display.width", 120)
os.makedirs("data", exist_ok=True)
os.makedirs("charts", exist_ok=True)

# %% [markdown]
# ## Step 0 - Create the housing dataset

# %%
rng = np.random.default_rng(2024)
n = 1000
area = rng.normal(1500, 450, n).clip(500, 3500).round()                   # square feet
bedrooms = np.clip((area / 600 + rng.normal(0, 0.7, n)).round(), 1, 6)
bathrooms = np.clip((bedrooms * 0.6 + rng.normal(0, 0.5, n)).round(), 1, 5)
age = rng.integers(0, 40, n)                                              # years
distance = rng.gamma(3.0, 3.0, n).round(1)                                # km to city centre
garage = rng.integers(0, 2, n)
price = (25_000 + 110 * area + 8_000 * bedrooms + 12_000 * bathrooms
         - 900 * age - 2_500 * distance + 9_000 * garage + rng.normal(0, 25_000, n))

housing = pd.DataFrame({"area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
                        "age_years": age, "distance_km": distance, "garage": garage,
                        "price": price.round(0)})
housing.to_csv("data/housing.csv", index=False)
print("Saved data/housing.csv with shape", housing.shape)

# %% [markdown]
# ## Step 1 - Look at the data

# %%
df = pd.read_csv("data/housing.csv")
print("Missing values:", int(df.isna().sum().sum()))
df.describe().round(1)

# %%
print("Correlation of each feature with price:\n")
print(df.corr()["price"].drop("price").sort_values(ascending=False).round(3).to_string())

plt.figure(figsize=(6.5, 4.5))
plt.scatter(df["area_sqft"], df["price"], s=10, alpha=0.5)
plt.xlabel("Area (sq ft)")
plt.ylabel("Price")
plt.title("Price vs area")
plt.tight_layout()
plt.savefig("charts/price_vs_area.png", dpi=150)
plt.show()

# %% [markdown]
# ## Step 2 - Train / test split and model training

# %%
X = df.drop(columns="price")
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train rows:", len(X_train), "| Test rows:", len(X_test))

model = LinearRegression().fit(X_train, y_train)
coef = pd.Series(model.coef_, index=X.columns).round(1)
print("\nIntercept:", round(model.intercept_, 1))
print("Learned coefficients (price change per +1 unit):\n", coef.to_string())

# %% [markdown]
# ## Step 3 - Predictions and MSE metrics

# %%
pred_train = model.predict(X_train)
pred_test = model.predict(X_test)

mse_train = mean_squared_error(y_train, pred_train)
mse_test = mean_squared_error(y_test, pred_test)
rmse_test = np.sqrt(mse_test)
mae_test = mean_absolute_error(y_test, pred_test)
r2_test = r2_score(y_test, pred_test)

print(f"MSE  (train): {mse_train:,.0f}")
print(f"MSE  (test) : {mse_test:,.0f}")
print(f"RMSE (test) : {rmse_test:,.0f}   <- typical error in price units")
print(f"MAE  (test) : {mae_test:,.0f}")
print(f"R2   (test) : {r2_test:.4f}")

# %% [markdown]
# ## Step 4 - Is the model actually good? Compare with baselines

# %%
baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
mse_base = mean_squared_error(y_test, baseline.predict(X_test))

simple = LinearRegression().fit(X_train[["area_sqft"]], y_train)
mse_simple = mean_squared_error(y_test, simple.predict(X_test[["area_sqft"]]))

cv_mse = -cross_val_score(LinearRegression(), X, y, cv=5, scoring="neg_mean_squared_error")

comparison = pd.DataFrame({
    "model": ["Mean-price baseline", "Simple regression (area only)", "Multiple linear regression"],
    "test MSE": [mse_base, mse_simple, mse_test]}).round(0)
comparison["test MSE"] = comparison["test MSE"].map("{:,.0f}".format)
print(comparison.to_string(index=False))
print(f"\n5-fold cross-validated MSE: mean = {cv_mse.mean():,.0f}  (folds: {', '.join(f'{v:,.0f}' for v in cv_mse)})")

# %% [markdown]
# ## Step 5 - Visualise predictions and residuals

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(y_test, pred_test, s=14, alpha=0.6)
lims = [min(y_test.min(), pred_test.min()), max(y_test.max(), pred_test.max())]
axes[0].plot(lims, lims, "r--", label="perfect prediction")
axes[0].set_xlabel("Actual price")
axes[0].set_ylabel("Predicted price")
axes[0].set_title("Actual vs predicted (test set)")
axes[0].legend()

residuals = y_test - pred_test
axes[1].hist(residuals, bins=30, color="tab:green", alpha=0.8)
axes[1].axvline(0, color="black", linewidth=1)
axes[1].set_xlabel("Residual (actual - predicted)")
axes[1].set_title("Residual distribution")
plt.tight_layout()
plt.savefig("charts/actual_vs_predicted.png", dpi=150)
plt.show()
print("Mean residual:", round(residuals.mean(), 1), "(close to 0 = unbiased)")

# %% [markdown]
# ## Step 6 - Predict the price of a new house

# %%
new_house = pd.DataFrame([{"area_sqft": 1800, "bedrooms": 3, "bathrooms": 2,
                           "age_years": 8, "distance_km": 6.0, "garage": 1}])
print(f"Predicted price for the new house: {model.predict(new_house)[0]:,.0f}")

# Optional: use the REAL California Housing data (needs internet the first time)
# from sklearn.datasets import fetch_california_housing
# data = fetch_california_housing(as_frame=True)
# X, y = data.data, data.target

# %% [markdown]
# ## Summary
# A linear regression model trained on 800 houses predicts unseen houses far better than the mean-price baseline. MSE, RMSE, MAE and R2 on the test set, a 5-fold cross-validation and residual plots all agree that the model generalises well.
