import pandas as pd
import numpy as np
from scipy import stats
import os

class DataCleaner:
    def __init__(self, df):
        self.df = df.copy()
        self.original_shape = df.shape
    
    def handle_missing_values(self):
        """Handle missing values in the dataset"""
        print("=" * 50)
        print("STEP 2: DATA CLEANING")
        print("=" * 50)
        
        print("\n1. Missing Value Treatment:")
        missing_before = self.df.isnull().sum().sum()
        print(f"Missing values before cleaning: {missing_before}")
        
        if missing_before > 0:
            # Handle numerical columns - fill with median
            numerical_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if self.df[col].isnull().sum() > 0:
                    median_val = self.df[col].median()
                    self.df[col].fillna(median_val, inplace=True)
                    print(f"   ✓ Filled {col} missing values with median: {median_val}")
            
            # Handle categorical columns - fill with mode
            categorical_cols = self.df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if self.df[col].isnull().sum() > 0:
                    mode_val = self.df[col].mode()[0] if not self.df[col].mode().empty else 'Unknown'
                    self.df[col].fillna(mode_val, inplace=True)
                    print(f"   ✓ Filled {col} missing values with mode: {mode_val}")
        
        missing_after = self.df.isnull().sum().sum()
        print(f"Missing values after cleaning: {missing_after}")
    
    def remove_duplicates(self):
        """Remove duplicate records"""
        print("\n2. Duplicate Removal:")
        duplicates_before = self.df.duplicated().sum()
        print(f"Duplicate rows before removal: {duplicates_before}")
        
        if duplicates_before > 0:
            self.df.drop_duplicates(inplace=True)
            duplicates_after = self.df.duplicated().sum()
            print(f"✓ Removed {duplicates_before} duplicate rows")
            print(f"Duplicate rows after removal: {duplicates_after}")
        else:
            print("✓ No duplicate rows found")
    
    def detect_outliers(self, method='iqr'):
        """Detect and handle outliers"""
        print(f"\n3. Outlier Detection (using {method.upper()} method):")
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        outlier_info = {}
        
        for col in numerical_cols:
            if method == 'iqr':
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
                outlier_count = len(outliers)
                
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(self.df[col]))
                outliers = self.df[z_scores > 3]
                outlier_count = len(outliers)
            
            outlier_info[col] = outlier_count
            print(f"   {col}: {outlier_count} outliers detected")
        
        return outlier_info
    
    def handle_outliers(self, method='cap', outlier_info=None):
        """Handle outliers using specified method"""
        print(f"\n4. Outlier Treatment (using {method} method):")
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            if method == 'cap':
                # Cap outliers at 5th and 95th percentiles
                lower_cap = self.df[col].quantile(0.05)
                upper_cap = self.df[col].quantile(0.95)
                
                original_outliers = ((self.df[col] < lower_cap) | (self.df[col] > upper_cap)).sum()
                
                self.df[col] = np.where(self.df[col] < lower_cap, lower_cap, self.df[col])
                self.df[col] = np.where(self.df[col] > upper_cap, upper_cap, self.df[col])
                
                print(f"   ✓ Capped {original_outliers} outliers in {col}")
            
            elif method == 'remove':
                # Remove rows with outliers (be careful with this method)
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                before_count = len(self.df)
                self.df = self.df[(self.df[col] >= lower_bound) & (self.df[col] <= upper_bound)]
                after_count = len(self.df)
                
                print(f"   ✓ Removed {before_count - after_count} outlier rows for {col}")
    
    def convert_data_types(self):
        """Convert data types appropriately"""
        print("\n5. Data Type Conversion:")
        
        # Auto-detect and convert data types
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                # Try to convert to numeric if possible
                try:
                    # Remove any currency symbols, commas, etc.
                    cleaned_col = self.df[col].astype(str).str.replace('[$,]', '', regex=True)
                    numeric_col = pd.to_numeric(cleaned_col, errors='coerce')
                    
                    # If conversion is successful for most values, convert
                    if numeric_col.notna().sum() / len(numeric_col) > 0.8:
                        self.df[col] = numeric_col
                        print(f"   ✓ Converted {col} to numeric")
                except:
                    pass
        
        print("   Current data types:")
        for col, dtype in self.df.dtypes.items():
            print(f"     {col}: {dtype}")
    
    def fix_inconsistent_data(self):
        """Fix formatting and consistency issues"""
        print("\n6. Inconsistent Data Fixing:")
        
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            # Remove leading/trailing whitespace
            original_values = self.df[col].nunique()
            self.df[col] = self.df[col].astype(str).str.strip()
            
            # Standardize case (title case for names, upper for codes)
            if 'name' in col.lower() or 'brand' in col.lower():
                self.df[col] = self.df[col].str.title()
            elif len(self.df[col].iloc[0]) <= 5:  # Likely codes
                self.df[col] = self.df[col].str.upper()
            
            new_values = self.df[col].nunique()
            if original_values != new_values:
                print(f"   ✓ Standardized {col}: {original_values} → {new_values} unique values")
    
    def get_cleaned_data(self):
        """Return the cleaned dataset"""
        print(f"\n✓ Data cleaning completed!")
        print(f"Original shape: {self.original_shape}")
        print(f"Cleaned shape: {self.df.shape}")
        print(f"Rows removed: {self.original_shape[0] - self.df.shape[0]}")
        
        return self.df
    
    def save_cleaned_data(self, output_path="data/cleaned_data.csv"):
        """Save the cleaned data"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.df.to_csv(output_path, index=False)
        print(f"✓ Cleaned data saved to {output_path}")

if __name__ == "__main__":
    # Load data from previous step
    df = pd.read_csv("data/raw_data.csv")
    
    # Clean the data
    cleaner = DataCleaner(df)
    cleaner.handle_missing_values()
    cleaner.remove_duplicates()
    outlier_info = cleaner.detect_outliers()
    cleaner.handle_outliers(method='cap')
    cleaner.convert_data_types()
    cleaner.fix_inconsistent_data()
    
    # Get and save cleaned data
    cleaned_df = cleaner.get_cleaned_data()
    cleaner.save_cleaned_data()