import pandas as pd

# Load dataset
df = pd.read_csv("train.csv")

# Display first 5 rows
print(df.head())

# Dataset information
print(df.info())

# Check missing values
print(df.isnull().sum())

# Count total missing values
print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Display columns with missing values
print("\nColumns with Missing Values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Separate numerical and categorical columns
num_cols = df.select_dtypes(include=["number"]).columns
cat_cols = df.select_dtypes(include=["str", "object"]).columns

# Fill numerical missing values with median
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical missing values with Unknown
for col in cat_cols:
    df[col] = df[col].fillna("Unknown")

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum().sum())

# Separate features and target
X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# Convert categorical columns into numerical columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

print("\nShape After Encoding:")
print(X.shape)

print("\nFirst 5 Rows After Encoding:")
print(X.head())

from sklearn.model_selection import train_test_split

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict house prices
y_pred = model.predict(X_test)

# Evaluate the model
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\nR2 Score:", r2)
print("Mean Absolute Error:", mae)


import matplotlib.pyplot as plt

# Plot actual vs predicted prices
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.6)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")

# Perfect prediction reference line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.savefig("actual_vs_predicted.png")
plt.show()