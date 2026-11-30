
import pandas as pd

# Load the student dataset
data = pd.read_csv("student-mat.csv", sep=";")

# Display first 5 rows
print("\nFIRST FIVE STUDENTS:")
print(data.head())

# Display dataset information
print("\nDATASET INFORMATION:")
print(data.info())

# Display number of rows and columns
print("\nDATASET SHAPE:")
print(data.shape)

# Display column names
print("\nCOLUMN NAMES:")
print(data.columns.tolist())

# Display final grades
print("\nFINAL GRADES:")
print(data["G3"].head())
