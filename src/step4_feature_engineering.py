import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
import os

class FeatureEngineer:
    def __init__(self, df):
        self.df = df.copy()
        self.encoders = {}
        self.scalers = {}
        self.feature_names = []
        
    def categorical_encoding(self, encoding_method='auto'):
        """Encode categorical variables"""
        print("=" * 50)
        print("STEP 4: FEATURE ENGINEERING")
        print("=" * 50)
        
        print("\n1. Categorical Encoding:")
        
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        if len(categorical_cols) == 0:
            print("   No categorical columns found")
            return self.df
        
        encoded_df = self.df.copy()
        
        for col in categorical_cols:
            unique_values = self.df[col].nunique()
            print(f"\n   Processing {col} ({unique_values} unique values):")
            
            if encoding_method == 'auto':
                # Auto-select encoding method based on cardinality
                if unique_values <= 2:
                    method = 'label'
                elif unique_values <= 10:
                    method = 'onehot'
                else:
                    method = 'label'
            else:
                method = encoding_method
            
            if method == 'label':
                # Label Encoding
                le = LabelEncoder()
                encoded_df[col] = le.fit_transform(self.df[col].astype(str))
                self.encoders[col] = {'type': 'label', 'encoder': le}
                print(f"     ✓ Applied Label Encoding")
                
            elif method == 'onehot':
                # One-Hot Encoding
                dummies = pd.get_dummies(self.df[col], prefix=col, drop_first=True)
                encoded_df = pd.concat([encoded_df.drop(col, axis=1), dummies], axis=1)
                self.encoders[col] = {'type': 'onehot', 'columns': dummies.columns.tolist()}
                print(f"     ✓ Applied One-Hot Encoding ({len(dummies.columns)} new columns)")
        
        self.df = encoded_df
        print(f"\n   ✓ Categorical encoding completed. Shape: {self.df.shape}")
        return self.df
    
    def feature_scaling(self, method='standard', exclude_target=True, target_column=None):
        """Scale numerical features"""
        print(f"\n2. Feature Scaling (using {method} scaling):")
        
        # Auto-detect target column if not specified
        if target_column is None and exclude_target:
            target_candidates = ['price', 'cost', 'value', 'target', 'y']
            for candidate in target_candidates:
                matching_cols = [col for col in self.df.columns if candidate.lower() in col.lower()]
                if matching_cols:
                    target_column = matching_cols[0]
                    break
        
        # Get numerical columns (excluding target if specified)
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if target_column and target_column in numerical_cols and exclude_target:
            numerical_cols.remove(target_column)
            print(f"   Excluding target column '{target_column}' from scaling")
        
        if len(numerical_cols) == 0:
            print("   No numerical columns found for scaling")
            return self.df
        
        # Apply scaling
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        else:
            print(f"   Unknown scaling method: {method}")
            return self.df
        
        # Fit and transform
        scaled_data = scaler.fit_transform(self.df[numerical_cols])
        
        # Replace original columns with scaled versions
        for i, col in enumerate(numerical_cols):
            self.df[col] = scaled_data[:, i]
        
        self.scalers['features'] = {'scaler': scaler, 'columns': numerical_cols}
        print(f"   ✓ Scaled {len(numerical_cols)} numerical features")
        
        # Show scaling statistics
        print("   Scaling Statistics:")
        for col in numerical_cols[:5]:  # Show first 5 columns
            print(f"     {col}: mean={self.df[col].mean():.3f}, std={self.df[col].std():.3f}")
        
        return self.df
    
    def feature_selection(self, target_column=None, k=10, method='f_regression'):
        """Select most important features"""
        print(f"\n3. Feature Selection (selecting top {k} features):")
        
        # Auto-detect target column if not specified
        if target_column is None:
            target_candidates = ['price', 'cost', 'value', 'target', 'y']
            for candidate in target_candidates:
                matching_cols = [col for col in self.df.columns if candidate.lower() in col.lower()]
                if matching_cols:
                    target_column = matching_cols[0]
                    break
        
        if target_column is None or target_column not in self.df.columns:
            print("   No suitable target column found for feature selection")
            return self.df
        
        # Prepare features and target
        X = self.df.drop(target_column, axis=1)
        y = self.df[target_column]
        
        # Ensure all features are numerical
        X = X.select_dtypes(include=[np.number])
        
        if len(X.columns) == 0:
            print("   No numerical features available for selection")
            return self.df
        
        # Adjust k if necessary
        k = min(k, len(X.columns))
        
        # Apply feature selection
        if method == 'f_regression':
            selector = SelectKBest(score_func=f_regression, k=k)
        elif method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_regression, k=k)
        else:
            print(f"   Unknown selection method: {method}")
            return self.df
        
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
        
        # Get feature scores
        feature_scores = dict(zip(X.columns, selector.scores_))
        sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
        
        print(f"   ✓ Selected {len(selected_features)} features out of {len(X.columns)}")
        print("   Top selected features:")
        for i, (feature, score) in enumerate(sorted_features[:k], 1):
            print(f"     {i}. {feature}: {score:.3f}")
        
        # Create new dataframe with selected features + target
        self.df = self.df[selected_features + [target_column]]
        self.feature_names = selected_features
        
        return self.df
    
    def create_new_features(self, target_column=None):
        """Create derived features"""
        print("\n4. New Feature Creation:")
        
        original_features = len(self.df.columns)
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target column from feature creation
        if target_column and target_column in numerical_cols:
            numerical_cols.remove(target_column)
        
        if len(numerical_cols) < 2:
            print("   Need at least 2 numerical features for feature creation")
            return self.df
        
        new_features_created = 0
        
        # Create interaction features (limited to avoid explosion)
        print("   Creating interaction features:")
        for i in range(min(3, len(numerical_cols))):
            for j in range(i+1, min(3, len(numerical_cols))):
                col1, col2 = numerical_cols[i], numerical_cols[j]
                
                # Multiplication interaction
                new_col_name = f"{col1}_x_{col2}"
                self.df[new_col_name] = self.df[col1] * self.df[col2]
                new_features_created += 1
                print(f"     ✓ Created {new_col_name}")
                
                # Ratio feature (avoid division by zero)
                if (self.df[col2] != 0).all():
                    new_col_name = f"{col1}_div_{col2}"
                    self.df[new_col_name] = self.df[col1] / self.df[col2]
                    new_features_created += 1
                    print(f"     ✓ Created {new_col_name}")
        
        # Create polynomial features (squared terms)
        print("   Creating polynomial features:")
        for col in numerical_cols[:3]:  # Limit to first 3 columns
            new_col_name = f"{col}_squared"
            self.df[new_col_name] = self.df[col] ** 2
            new_features_created += 1
            print(f"     ✓ Created {new_col_name}")
        
        # Create binned features for continuous variables
        print("   Creating binned features:")
        for col in numerical_cols[:2]:  # Limit to first 2 columns
            try:
                new_col_name = f"{col}_binned"
                self.df[new_col_name] = pd.cut(self.df[col], bins=5, labels=['Low', 'Low-Med', 'Medium', 'Med-High', 'High'])
                # Convert to numerical
                le = LabelEncoder()
                self.df[new_col_name] = le.fit_transform(self.df[new_col_name].astype(str))
                new_features_created += 1
                print(f"     ✓ Created {new_col_name}")
            except:
                pass
        
        print(f"\n   ✓ Created {new_features_created} new features")
        print(f"   Total features: {original_features} → {len(self.df.columns)}")
        
        return self.df
    
    def get_feature_info(self):
        """Get information about engineered features"""
        print("\n5. Feature Engineering Summary:")
        
        info = {
            'total_features': len(self.df.columns),
            'numerical_features': len(self.df.select_dtypes(include=[np.number]).columns),
            'categorical_features': len(self.df.select_dtypes(include=['object']).columns),
            'encoders_used': list(self.encoders.keys()),
            'scalers_used': list(self.scalers.keys()),
            'feature_names': self.df.columns.tolist()
        }
        
        print(f"   Total features: {info['total_features']}")
        print(f"   Numerical features: {info['numerical_features']}")
        print(f"   Categorical features: {info['categorical_features']}")
        print(f"   Encoders applied: {len(info['encoders_used'])}")
        print(f"   Scalers applied: {len(info['scalers_used'])}")
        
        return info
    
    def save_engineered_data(self, output_path="data/engineered_data.csv"):
        """Save the engineered dataset"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.df.to_csv(output_path, index=False)
        print(f"\n✓ Engineered data saved to {output_path}")
        
        # Save encoders and scalers info
        import pickle
        with open("data/encoders.pkl", "wb") as f:
            pickle.dump(self.encoders, f)
        with open("data/scalers.pkl", "wb") as f:
            pickle.dump(self.scalers, f)
        print("✓ Encoders and scalers saved")

if __name__ == "__main__":
    # Load cleaned data
    df = pd.read_csv("data/cleaned_data.csv")
    
    # Feature engineering
    engineer = FeatureEngineer(df)
    engineer.categorical_encoding()
    engineer.feature_scaling(method='standard')
    engineer.create_new_features()
    engineer.feature_selection(k=15)
    engineer.get_feature_info()
    engineer.save_engineered_data()