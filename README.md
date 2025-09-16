# car-price-analysis
car price prediction project using Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn, a great example is:
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# -------------------------------
# 📦 Step 1: Create the dataset
# -------------------------------
data = {
    'Car_Name': ['Honda City', 'Maruti Alto', 'Hyundai i20', 'Ford Figo'],
    'Year': [2015, 2012, 2018, 2016],
    'Selling_Price': [4.5, 2.0, 5.2, 3.8],  # In lakhs
    'Present_Price': [7.0, 3.5, 8.0, 6.0],  # In lakhs
    'Kms_Driven': [50000, 80000, 40000, 60000],
    'Fuel_Type': ['Petrol', 'Petrol', 'Diesel', 'Diesel']
}

df = pd.DataFrame(data)

# -------------------------------
# 🧮 Step 2: Data preprocessing
# -------------------------------
df['Car_Age'] = 2025 - df['Year']

print("Missing values in each column:\n", df.isnull().sum())
print("\nData Summary:\n", df.describe())

avg_price = np.mean(df['Selling_Price'])
print(f"\nAverage Selling Price: ₹{avg_price:.2f} lakhs")

# -------------------------------
# 📊 Step 3: Visualizations
# -------------------------------
sns.set(style='whitegrid')

# Scatter plot with regression line
plt.figure(figsize=(8,6))
sns.regplot(x='Car_Age', y='Selling_Price', data=df,
            scatter_kws={'s':100, 'color':'green'},
            line_kws={'color':'red'})
plt.title("Selling Price vs Car Age with Regression Line")
plt.xlabel("Car Age (Years)")
plt.ylabel("Selling Price (₹ in lakhs)")
plt.tight_layout()
plt.show()

# Histogram of Selling Price
plt.figure(figsize=(8,6))
sns.histplot(df['Selling_Price'], bins=5, kde=True, color='blue')
plt.title("Distribution of Selling Prices")
plt.xlabel("Selling Price (₹ in lakhs)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Boxplot of Kms Driven
plt.figure(figsize=(8,6))
sns.boxplot(x=df['Kms_Driven'], color='orange')
plt.title("Boxplot of Kilometers Driven")
plt.xlabel("Kilometers Driven")
plt.tight_layout()
plt.show()

# Fuel Type Distribution
plt.figure(figsize=(6,5))
sns.countplot(x='Fuel_Type', data=df, palette='pastel')
plt.title("Fuel Type Distribution")
plt.xlabel("Fuel Type")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Correlation Matrix
corr = df.select_dtypes(include=[np.number]).corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()

# -------------------------------
# 📈 Step 4: Linear Regression
# -------------------------------
X = df[['Car_Age']]
y = df['Selling_Price']

model = LinearRegression()
model.fit(X, y)

print(f"\nLinear Regression Model:\nSelling Price = {model.intercept_:.2f} + ({model.coef_[0]:.2f} * Car Age)")

y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
print(f"R² Score of the model: {r2:.2f}")

# Prediction for a 5-year-old car
predicted_price = model.predict(np.array([[5]]))
print(f"Predicted Selling Price for a 5-year-old car: ₹{predicted_price[0]:.2f} lakhs")
