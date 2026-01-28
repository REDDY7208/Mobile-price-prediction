import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
import os

class DataPreprocessor:
    def __init__(self, df):
        self.df = df.copy()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.final_scaler = None
        
    def prepare_features_target(self, target_column=None):
        """Separate features and target variable"""
        print("=" * 50)
        print("STEP 5: DATA PREPROCESSING")
        print("=" * 50)
        
        print("\n1. Preparing Features and Target:")
        
        # Auto-detect target column if not specified
        if target_column is None:
            target_candidates = ['price', 'cost', 'value', 'target', 'y']
            for candidate in target_candidates:
                matching_cols = [col for col in self.df.columns if candidate.lower() in col.lower()]
                if matching_cols:
                    target_column = matching_cols[0]
                    break
        
        if target_column is None:
            # Use last column as target
            target_column = self.df.columns[-1]
            print(f"   No target column specified, using last column: '{target_column}'")
        else:
            print(f"   Target column: '{target_column}'")
        
        if target_column not in self.df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        # Separate features and target
        X = self.df.drop(target_column, axis=1)
        y = self.df[target_column]
        
        print(f"   Features shape: {X.shape}")
        print(f"   Target shape: {y.shape}")
        print(f"   Feature columns: {list(X.columns)}")
        
        return X, y, target_column
    
    def handle_categorical_variables(self, X, method='auto'):
        """Handle any remaining categorical variables"""
        print(f"\n2. Handling Categorical Variables (method: {method}):")
        
        categorical_cols = X.select_dtypes(include=['object']).columns
        
        if len(categorical_cols) == 0:
            print("   ✓ No categorical variables found")
            return X
        
        print(f"   Found {len(categorical_cols)} categorical columns: {list(categorical_cols)}")
        
        X_processed = X.copy()
        
        for col in categorical_cols:
            unique_values = X[col].nunique()
            print(f"   Processing {col} ({unique_values} unique values):")
            
            if method == 'auto':
                if unique_values <= 2:
                    encoding_method = 'label'
                elif unique_values <= 10:
                    encoding_method = 'onehot'
                else:
                    encoding_method = 'label'
            else:
                encoding_method = method
            
            if encoding_method == 'label':
                le = LabelEncoder()
                X_processed[col] = le.fit_transform(X[col].astype(str))
                print(f"     ✓ Applied Label Encoding")
                
            elif encoding_method == 'onehot':
                dummies = pd.get_dummies(X[col], prefix=col, drop_first=True)
                X_processed = pd.concat([X_processed.drop(col, axis=1), dummies], axis=1)
                print(f"     ✓ Applied One-Hot Encoding ({len(dummies.columns)} new columns)")
        
        print(f"   Final features shape: {X_processed.shape}")
        return X_processed
    
    def apply_final_scaling(self, X, method='standard'):
        """Apply final scaling to all features"""
        print(f"\n3. Final Feature Scaling (method: {method}):")
        
        # Ensure all columns are numerical
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) != len(X.columns):
            print("   Warning: Some non-numerical columns found, converting...")
            X = X.select_dtypes(include=[np.number])
        
        if method == 'standard':
            scaler = StandardScaler()
            print("   Using StandardScaler (mean=0, std=1)")
        elif method == 'minmax':
            scaler = MinMaxScaler()
            print("   Using MinMaxScaler (range 0-1)")
        elif method == 'none':
            print("   No scaling applied")
            return X
        else:
            print(f"   Unknown scaling method '{method}', using StandardScaler")
            scaler = StandardScaler()
        
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        self.final_scaler = scaler
        
        print(f"   ✓ Scaled {len(X.columns)} features")
        print("   Scaling statistics (first 5 features):")
        for col in X_scaled.columns[:5]:
            print(f"     {col}: mean={X_scaled[col].mean():.3f}, std={X_scaled[col].std():.3f}")
        
        return X_scaled
    
    def train_test_split_data(self, X, y, test_size=0.2, random_state=42, stratify=None):
        """Split data into training and testing sets"""
        print(f"\n4. Train-Test Split (test_size={test_size}):")
        
        # For regression, we don't use stratify unless y is categorical
        if stratify is not None and len(np.unique(y)) > 10:
            print("   Target has many unique values, not using stratification")
            stratify = None
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )
        
        print(f"   Training set: {self.X_train.shape[0]} samples")
        print(f"   Testing set: {self.X_test.shape[0]} samples")
        print(f"   Features: {self.X_train.shape[1]}")
        
        # Show target distribution
        print(f"\n   Target variable statistics:")
        print(f"   Training set - Mean: {self.y_train.mean():.3f}, Std: {self.y_train.std():.3f}")
        print(f"   Testing set - Mean: {self.y_test.mean():.3f}, Std: {self.y_test.std():.3f}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def validate_preprocessing(self):
        """Validate the preprocessing results"""
        print("\n5. Preprocessing Validation:")
        
        if self.X_train is None:
            print("   ✗ No training data found. Run train_test_split first.")
            return False
        
        # Check for missing values
        train_missing = self.X_train.isnull().sum().sum()
        test_missing = self.X_test.isnull().sum().sum()
        
        print(f"   Missing values in training set: {train_missing}")
        print(f"   Missing values in testing set: {test_missing}")
        
        # Check for infinite values
        train_inf = np.isinf(self.X_train.select_dtypes(include=[np.number])).sum().sum()
        test_inf = np.isinf(self.X_test.select_dtypes(include=[np.number])).sum().sum()
        
        print(f"   Infinite values in training set: {train_inf}")
        print(f"   Infinite values in testing set: {test_inf}")
        
        # Check data types
        non_numeric_train = len(self.X_train.select_dtypes(exclude=[np.number]).columns)
        non_numeric_test = len(self.X_test.select_dtypes(exclude=[np.number]).columns)
        
        print(f"   Non-numeric columns in training set: {non_numeric_train}")
        print(f"   Non-numeric columns in testing set: {non_numeric_test}")
        
        # Check feature consistency
        train_cols = set(self.X_train.columns)
        test_cols = set(self.X_test.columns)
        
        if train_cols != test_cols:
            print("   ✗ Feature mismatch between training and testing sets")
            return False
        
        # Overall validation
        is_valid = (train_missing == 0 and test_missing == 0 and 
                   train_inf == 0 and test_inf == 0 and
                   non_numeric_train == 0 and non_numeric_test == 0)
        
        if is_valid:
            print("   ✓ All preprocessing validation checks passed!")
        else:
            print("   ✗ Some validation checks failed. Please review the data.")
        
        return is_valid
    
    def save_preprocessed_data(self, output_dir="data"):
        """Save the preprocessed datasets"""
        print("\n6. Saving Preprocessed Data:")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save training and testing sets
        self.X_train.to_csv(f"{output_dir}/X_train.csv", index=False)
        self.X_test.to_csv(f"{output_dir}/X_test.csv", index=False)
        self.y_train.to_csv(f"{output_dir}/y_train.csv", index=False)
        self.y_test.to_csv(f"{output_dir}/y_test.csv", index=False)
        
        print(f"   ✓ Training features saved: {output_dir}/X_train.csv")
        print(f"   ✓ Testing features saved: {output_dir}/X_test.csv")
        print(f"   ✓ Training target saved: {output_dir}/y_train.csv")
        print(f"   ✓ Testing target saved: {output_dir}/y_test.csv")
        
        # Save scaler if available
        if self.final_scaler is not None:
            import pickle
            with open(f"{output_dir}/final_scaler.pkl", "wb") as f:
                pickle.dump(self.final_scaler, f)
            print(f"   ✓ Scaler saved: {output_dir}/final_scaler.pkl")
        
        # Save preprocessing summary
        summary = {
            'train_shape': self.X_train.shape,
            'test_shape': self.X_test.shape,
            'features': list(self.X_train.columns),
            'target_stats': {
                'train_mean': float(self.y_train.mean()),
                'train_std': float(self.y_train.std()),
                'test_mean': float(self.y_test.mean()),
                'test_std': float(self.y_test.std())
            }
        }
        
        import json
        with open(f"{output_dir}/preprocessing_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"   ✓ Summary saved: {output_dir}/preprocessing_summary.json")

if __name__ == "__main__":
    # Load engineered data
    df = pd.read_csv("data/engineered_data.csv")
    
    # Preprocessing
    preprocessor = DataPreprocessor(df)
    X, y, target_col = preprocessor.prepare_features_target()
    X = preprocessor.handle_categorical_variables(X)
    X = preprocessor.apply_final_scaling(X, method='standard')
    X_train, X_test, y_train, y_test = preprocessor.train_test_split_data(X, y)
    preprocessor.validate_preprocessing()
    preprocessor.save_preprocessed_data()