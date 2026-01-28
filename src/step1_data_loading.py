import pandas as pd
import numpy as np
import os

class DataLoader:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
    
    def load_dataset(self):
        """Load the dataset from CSV file"""
        print("=" * 50)
        print("STEP 1: DATA LOADING & EXPLORATION")
        print("=" * 50)
        
        try:
            self.df = pd.read_csv(self.file_path)
            print(f"✓ Dataset loaded successfully from {self.file_path}")
            return True
        except Exception as e:
            print(f"✗ Error loading dataset: {e}")
            return False
    
    def explore_data(self):
        """Perform initial data exploration"""
        if self.df is None:
            print("✗ No data loaded. Please load dataset first.")
            return
        
        print(f"\n1. Dataset Shape: {self.df.shape[0]} rows × {self.df.shape[1]} columns")
        
        print("\n2. Column Names:")
        for i, col in enumerate(self.df.columns, 1):
            print(f"   {i}. {col}")
        
        print("\n3. First 5 rows:")
        print(self.df.head())
        
        print("\n4. Dataset Info:")
        print(self.df.info())
        
        print("\n5. Basic Statistics:")
        print(self.df.describe())
        
        print("\n6. Missing Values:")
        missing = self.df.isnull().sum()
        print(missing)
        
        if missing.sum() > 0:
            print(f"\nTotal missing values: {missing.sum()}")
            print(f"Percentage missing: {(missing.sum() / len(self.df)) * 100:.2f}%")
        else:
            print("✓ No missing values found!")
        
        print("\n7. Data Types:")
        print(self.df.dtypes)
        
        print("\n8. Unique Values in Categorical Columns:")
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            unique_count = self.df[col].nunique()
            print(f"   {col}: {unique_count} unique values")
            if unique_count <= 15:
                print(f"      Values: {list(self.df[col].unique())}")
        
        return self.df
    
    def save_raw_data(self, output_path="data/raw_data.csv"):
        """Save the loaded data"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.df.to_csv(output_path, index=False)
        print(f"\n✓ Raw data saved to {output_path}")

if __name__ == "__main__":
    loader = DataLoader("../cell_phone_sales_data.csv")
    if loader.load_dataset():
        loader.explore_data()
        loader.save_raw_data()