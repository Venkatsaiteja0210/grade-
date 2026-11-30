
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 

# Load dataset
data = pd.read_csv("student-mat.csv", sep=";")
 
# 1. Dataset dimensions
print("Dataset Shape:", data.shape)

# 2. Column names
print("\nColumns:")
print(data.columns.tolist())

# 3. Statistical summary
print("\nStatistical Summary:")
print(data.describe())

# 4. Missing values
print("\nMissing Values:")
print(data.isnull().sum())

# 5. Average final grade
print("\nAverage Final Grade:")
print(data["G3"].mean())

# 6. Study time vs final grade
sns.boxplot(x="studytime", y="G3", data=data)
plt.title("Study Time vs Final Grade")
plt.xlabel("Study Time Category")
plt.ylabel("Final Grade")
plt.show()
