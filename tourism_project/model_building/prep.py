import pandas as pd
import os
from sklearn.model_selection import train_test_split

csv_path = 'tourism_project/data/tourism.csv'
print(f"Loading dataset from {csv_path} for preparation...")

if not os.path.exists(csv_path):
    print(f"Error: File not found at {csv_path}")
    raise FileNotFoundError(f"{csv_path} not found")

df = pd.read_csv(csv_path)

# 1. Standardize values in categorical columns
if 'Gender' in df.columns:
    df['Gender'] = df['Gender'].replace({'Fe Male': 'Female'})
    print("Standardized 'Gender' column values.")

# 2. Drop unnecessary column
cols_to_drop = ['CustomerID']
for col in cols_to_drop:
    if col in df.columns:
        df = df.drop(columns=[col])
        print(f"Dropped column: {col}")

# Drop any Unnamed index columns
unnamed_cols = [c for c in df.columns if 'unnamed' in c.lower()]
if unnamed_cols:
    df = df.drop(columns=unnamed_cols)
    print(f"Dropped unnamed columns: {unnamed_cols}")

# 3. Split into features and target
target_col = 'ProdTaken'
if target_col not in df.columns:
    print(f"Error: Target column {target_col} not found in dataset.")

X = df.drop(columns=[target_col])
y = df[target_col]

# 4. Perform stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Performed stratified split. Train size: {len(X_train)}, Test size: {len(X_test)}")

# 5. Save splits locally as CSVs
X_train.to_csv('Xtrain.csv', index=False)
X_test.to_csv('Xtest.csv', index=False)
y_train.to_csv('ytrain.csv', index=False)
y_test.to_csv('ytest.csv', index=False)
print("Train and Test splits saved successfully as CSV files.")
