#%%
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

#%%
# Load the dataset
data = pd.read_csv('china_solar_vs_carbon.csv')
X = data[['Solar Share of Electricity (%)']]
Y = data['Carbon Intensity (gCO2 per kWh)']

#%%
model = LinearRegression()
model.fit(X, Y)

slope = model.coef_[0]
r_squared = model.score(X, Y)

print(f"Slope: {slope}")
print(f"R-squared: {r_squared}")

#%%
plt.figure(figsize=(8, 5))
plt.scatter(X, Y, label="China, 2010-2024")
plt.plot(X, model.predict(X), color="red", label="Linear regression")

for _, row in data.iterrows():
    if row["Year"] in (2010, 2015, 2020, 2024):
        plt.annotate(int(row["Year"]),
                     (row["Solar Share of Electricity (%)"], row["Carbon Intensity (gCO2 per kWh)"]),
                     textcoords="offset points", xytext=(5, 5))

plt.title("China: solar share of electricity vs carbon intensity, 2010-2024")
plt.xlabel("Solar share of electricity (%)")
plt.ylabel("Carbon intensity of electricity (gCO2 per kWh)")
plt.legend()
plt.tight_layout()
# %%
