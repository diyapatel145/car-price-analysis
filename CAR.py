import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# Manual data entry
data = {
    'Car_Name': ['Honda City', 'Maruti Alto', 'Hyundai i20', 'Ford Figo'],
    'Year': [2015, 2012, 2018, 2016],
    'Selling_Price': [4.5, 2.0, 5.2, 3.8],  # In lakhs
    'Present_Price': [7.0, 3.5, 8.0, 6.0],  # In lakhs
    'Kms_Driven': [50000, 80000, 40000, 60000],
    'Fuel_Type': ['Petrol', 'Petrol', 'Diesel', 'Diesel']
}

# Create DataFrame
df = pd.DataFrame(data)

# Calculate car age as of 2025
df['Car_Age'] = 2025 - df['Year']

# Check for missing values
print("Missing values in each column:\n", df.isnull().sum())

# Display basic statistics
print("\nData Summary:\n", df.describe())

# Average Selling Price
avg_price = np.mean(df['Selling_Price'])
print(f"\nAverage Selling Price: ₹{avg_price:.2f} lakhs")

# Visualization styles
sns.set(style='whitegrid')

# Scatter plot: Selling Price vs Car Age with regression line
plt.figure(figsize=(8,6))
sns.regplot(x='Car_Age', y='Selling_Price', data=df, scatter_kws={'s':100, 'color':'green'}, line_kws={'color':'red'})
plt.title("Selling Price vs Car Age with Regression Line")
plt.xlabel("Car Age (Years)")
plt.ylabel("Selling Price (₹ in lakhs)")
plt.show()

# Histogram of Selling Price
plt.figure(figsize=(8,6))
sns.histplot(df['Selling_Price'], bins=5, kde=True, color='blue')
plt.title("Distribution of Selling Prices")
plt.xlabel("Selling Price (₹ in lakhs)")
plt.ylabel("Frequency")
plt.show()

# Box plot for Kms_Driven to identify outliers
plt.figure(figsize=(8,6))
sns.boxplot(x=df['Kms_Driven'], color='orange')
plt.title("Boxplot of Kilometers Driven")
plt.xlabel("Kilometers Driven")
plt.show()

# Fuel type distribution bar plot
plt.figure(figsize=(6,5))
sns.countplot(x='Fuel_Type', data=df, palette='pastel')
plt.title("Fuel Type Distribution")
plt.xlabel("Fuel Type")
plt.ylabel("Count")
plt.show()

# Correlation matrix heatmap
corr = df.corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix")
plt.show()

# Simple linear regression modeling Selling Price as a function of Car Age
X = df[['Car_Age']]
y = df['Selling_Price']

model = LinearRegression()
model.fit(X, y)

print(f"\nLinear Regression Model:\nSelling Price = {model.intercept_:.2f} + ({model.coef_[0]:.2f} * Car Age)")

# Predict selling price for a car age of 5 years
predicted_price = model.predict([[5]])
print(f"Predicted Selling Price for a 5-year-old car: ₹{predicted_price[0]:.2f} lakhs")
