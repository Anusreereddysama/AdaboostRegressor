import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create images folder
os.makedirs("images", exist_ok=True)

# Load dataset
df = pd.read_csv("data/raw/housing.csv")

# Display dataset
print(df.head())

# Dataset info
print(df.info())

# Missing values
print(df.isnull().sum())

# Remove duplicates
df = df.drop_duplicates()

# Correlation heatmap
plt.figure(figsize=(10,8))

sns.heatmap(df.corr(), annot=True, cmap="coolwarm")

plt.title("Correlation Heatmap")

# Save graph
plt.savefig("images/heatmap.png")

# Save processed dataset
df.to_csv("data/processed/cleaned_housing.csv", index=False)

print("Processed dataset saved successfully!")