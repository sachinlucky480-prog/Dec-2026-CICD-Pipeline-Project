import pandas as pd
import os
import sys

def register_data(file_path):
    print(f"Checking dataset at: {file_path}")
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        sys.exit(1)

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error reading the CSV file: {e}")
        sys.exit(1)

    expected_columns = [
        'CustomerID', 'ProdTaken', 'Age', 'TypeofContact', 'CityTier',
        'Occupation', 'Gender', 'NumberOfPersonVisiting', 'PreferredPropertyStar',
        'MaritalStatus', 'NumberOfTrips', 'Passport', 'OwnCar',
        'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome',
        'PitchSatisfactionScore', 'ProductPitched', 'NumberOfFollowups',
        'DurationOfPitch'
    ]

    missing_columns = [col for col in expected_columns if col not in df.columns]

    if missing_columns:
        print(f"Validation Failed. Missing columns: {missing_columns}")
        sys.exit(1)
    else: 
        print("Validation Successful: All required columns are present in the dataset.")

    print("\n--- Dataset Summary ---")
    print(f"Number of rows: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")

    if 'ProdTaken' in df.columns:
        print("\n--- Class Distribution of Target Variable (ProdTaken) ---")
        dist = df['ProdTaken'].value_counts(dropna=False)
        percentage = df['ProdTaken'].value_counts(normalize=True, dropna=False) * 100
        for val in dist.index:
            print(f"Class {val}: {dist[val]} ({percentage[val]:.2f}%)")
    else:
        print("Target column 'ProdTaken' not found.")

if __name__ == '__main__':
    csv_path = 'tourism_project/data/tourism.csv'
    register_data(csv_path)
