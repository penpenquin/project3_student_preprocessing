# STUDENT PERFORMANCE DATA PREPROCESSING
# Using Pandas, NumPy and Scikit-learn

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "student_performance.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 55)
print(" STUDENT PERFORMANCE DATA PREPROCESSING ")
print("=" * 55)

# STEP 1: Load the dataset
df = pd.read_csv(DATA_PATH)

print("\n========== 1. ORIGINAL DATASET ==========")
print(df)

# STEP 2: Inspect the dataset
print("\n========== 2. FIRST FIVE ROWS ==========")
print(df.head())

print("\n========== 3. DATASET SHAPE ==========")
print(df.shape)

print("\n========== 4. DATASET INFORMATION ==========")
df.info()

print("\n========== 5. NUMERIC COLUMN SUMMARY ==========")
print(df.describe())

print("\n========== 6. MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== 7. DUPLICATE ROWS ==========")
print(df.duplicated().sum())

# Identify numeric and categorical columns
numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
categorical_columns = df.select_dtypes(include="object").columns.tolist()

print("\n========== 8. NUMERIC COLUMNS ==========")
print(numeric_columns)

print("\n========== 9. CATEGORICAL COLUMNS ==========")
print(categorical_columns)

# STEP 3: Handle missing values
print("\n========== 10. MISSING VALUE HANDLING ==========")

# Introduce a missing value for demonstration
df.loc[2, 'Attendance'] = np.nan

print("\nMissing values before filling:")
print(df.isnull().sum())

# Separate features and target before splitting
X = df.drop(columns=['Marks'])
y = df['Marks']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Fill missing numeric values using training median
median_attendance = X_train['Attendance'].median()

X_train = X_train.copy()
X_test = X_test.copy()

X_train['Attendance'] = X_train['Attendance'].fillna(
    median_attendance
)
X_test['Attendance'] = X_test['Attendance'].fillna(
    median_attendance
)

print("\nMedian Attendance:", median_attendance)

print("\nMissing values after filling:")
print(X_train.isnull().sum())

# Save cleaned dataset
cleaned_df = df.copy()
cleaned_df['Attendance'] = cleaned_df['Attendance'].fillna(
    median_attendance
)
cleaned_df.to_csv(OUTPUT_DIR / "cleaned_dataset.csv", index=False)

# STEP 4: Encode categorical column
print("\n========== 11. ONE-HOT ENCODING ==========")

X_train_encoded = pd.get_dummies(
    X_train, columns=['Department'], dtype=int
)

X_test_encoded = pd.get_dummies(
    X_test, columns=['Department'], dtype=int
)

# Keep the same columns in training and testing data
X_test_encoded = X_test_encoded.reindex(
    columns=X_train_encoded.columns, fill_value=0
)

print("\nEncoded Training Data:")
print(X_train_encoded)

print("\nEncoded Testing Data:")
print(X_test_encoded)

# Save encoded dataset
encoded_df = pd.get_dummies(
    cleaned_df.drop(columns=['Marks']),
    columns=['Department'],
    dtype=int
)
encoded_df['Marks'] = cleaned_df['Marks']
encoded_df.to_csv(OUTPUT_DIR / "encoded_dataset.csv", index=False)

# ADDITIONAL TECHNIQUE 1: LABEL ENCODING
print("\n========== 12. LABEL ENCODING ==========")

label_encoder = LabelEncoder()

X_train_label_encoded = X_train.copy()
X_test_label_encoded = X_test.copy()

X_train_label_encoded['Department'] = label_encoder.fit_transform(
    X_train_label_encoded['Department']
)

X_test_label_encoded['Department'] = label_encoder.transform(
    X_test_label_encoded['Department']
)

print("\nLabel Encoded Training Data:")
print(X_train_label_encoded)

print("\nLabel Encoded Testing Data:")
print(X_test_label_encoded)

print("\nDepartment Mapping:")
print(dict(zip(
    label_encoder.classes_,
    label_encoder.transform(label_encoder.classes_)
)))

# Save label encoded dataset
label_encoded_df = cleaned_df.copy()

label_encoded_df['Department'] = label_encoder.transform(
    label_encoded_df['Department']
)

label_encoded_df.to_csv(
    OUTPUT_DIR / "label_encoded_dataset.csv",
    index=False
)

# STEP 5: Features and target
print("\n========== 13. FEATURES (X) AND TARGET (y) ==========")

print("X columns:", X_train_encoded.columns.tolist())
print("y values:", y_train.tolist())

# STEP 6: Training and testing split
print("\n========== 14. TRAINING AND TESTING DATA ==========")

print("Train:", X_train_encoded.shape, y_train.shape)
print("Test :", X_test_encoded.shape, y_test.shape)

# ADDITIONAL TECHNIQUE 2: NORMALIZATION
print("\n========== 15. NORMALIZATION (MIN-MAX SCALING) ==========")

numeric_cols = ['Study_Hours', 'Attendance']

minmax_scaler = MinMaxScaler()

X_train_normalized = X_train_encoded.copy()
X_test_normalized = X_test_encoded.copy()

X_train_normalized[numeric_cols] = minmax_scaler.fit_transform(
    X_train_normalized[numeric_cols]
)

X_test_normalized[numeric_cols] = minmax_scaler.transform(
    X_test_normalized[numeric_cols]
)

print("\nNormalized Training Data:")
print(X_train_normalized)

print("\nNormalized Testing Data:")
print(X_test_normalized)

# Save normalized datasets
X_train_normalized.to_csv(
    OUTPUT_DIR / "normalized_training_data.csv",
    index=False
)

X_test_normalized.to_csv(
    OUTPUT_DIR / "normalized_testing_data.csv",
    index=False
)

# STEP 7: Feature scaling
print("\n========== 16. STANDARDIZATION ==========")

numeric_cols = ['Study_Hours', 'Attendance']

scaler = StandardScaler()

X_train_scaled = X_train_encoded.copy()
X_test_scaled = X_test_encoded.copy()

X_train_scaled[numeric_cols] = scaler.fit_transform(
    X_train_scaled[numeric_cols]
)

X_test_scaled[numeric_cols] = scaler.transform(
    X_test_scaled[numeric_cols]
)

print("\nStandardized Training Data:")
print(X_train_scaled)

print("\nStandardized Testing Data:")
print(X_test_scaled)

# STEP 8: Save final datasets
X_train_scaled.to_csv(
    OUTPUT_DIR / "training_data.csv", index=False
)

X_test_scaled.to_csv(
    OUTPUT_DIR / "testing_data.csv", index=False
)

# Save dataset inspection results
with open(OUTPUT_DIR / "dataset_inspection.txt", "w") as file:
    file.write("DATASET INSPECTION\n")
    file.write("\nFirst Five Rows:\n")
    file.write(df.head().to_string())
    file.write("\n\nDataset Shape:\n")
    file.write(str(df.shape))
    file.write("\n\nDescription:\n")
    file.write(df.describe().to_string())
    file.write("\n\nMissing Values:\n")
    file.write(df.isnull().sum().to_string())
    file.write("\n\nDuplicate Rows:\n")
    file.write(str(df.duplicated().sum()))

# STEP 9: Correct preprocessing order
print("\n========== 17. CORRECT PREPROCESSING ORDER ==========")
print("1. Separate features and target.")
print("2. Split into training and testing sets.")
print("3. Fit imputers, encoders and scalers on training data.")
print("4. Transform testing data using fitted objects.")
print("5. Use Pipeline and ColumnTransformer in real projects.")

# STEP 10: Mini challenge summary
print("\n========== 18. MINI CHALLENGE REQUIREMENTS ==========")
print("1. Display first five rows and dataset shape.")
print("2. Identify numeric and categorical columns.")
print("3. Find missing values and duplicates.")
print("4. Handle missing values using median.")
print("5. Encode categorical Department column.")
print("6. Select X and y.")
print("7. Split into training and testing sets.")
print("8. Fit preprocessing only on training data.")

print("\n" + "=" * 55)
print(" PROJECT COMPLETED SUCCESSFULLY!")
print(" Check the outputs folder for saved files.")
print("=" * 55) 