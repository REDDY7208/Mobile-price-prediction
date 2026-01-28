import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.trained_models = {}
        self.model_results = {}
        
    def initialize_models(self):
        """Initialize different regression models"""
        print("=" * 50)
        print("STEP 6: MODEL SELECTION & TRAINING")
        print("=" * 50)
        
        print("\n1. Initializing Models:")
        
        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0, random_state=42),
            'Lasso Regression': Lasso(alpha=1.0, random_state=42),
            'Random Forest': RandomForestRegressor(
                n_estimators=100, 
                random_state=42, 
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100, 
                random_state=42
            ),
            'Support Vector Regression': SVR(
                kernel='rbf', 
                C=1.0, 
                gamma='scale'
            ),
            'Neural Network': MLPRegressor(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=42
            )
        }
        
        # Add XGBoost if available
        try:
            self.models['XGBoost'] = xgb.XGBRegressor(
                n_estimators=100,
                random_state=42,
                eval_metric='rmse'
            )
        except:
            print("   XGBoost not available, skipping...")
        
        # Add LightGBM if available
        try:
            self.models['LightGBM'] = lgb.LGBMRegressor(
                n_estimators=100,
                random_state=42,
                verbose=-1
            )
        except:
            print("   LightGBM not available, skipping...")
        
        print(f"   ✓ Initialized {len(self.models)} models:")
        for i, model_name in enumerate(self.models.keys(), 1):
            print(f"     {i}. {model_name}")
    
    def train_models(self, X_train, y_train):
        """Train all models"""
        print(f"\n2. Training Models on {X_train.shape[0]} samples:")
        
        for model_name, model in self.models.items():
            print(f"\n   Training {model_name}...")
            try:
                # Train the model
                model.fit(X_train, y_train)
                self.trained_models[model_name] = model
                print(f"   ✓ {model_name} trained successfully")
                
            except Exception as e:
                print(f"   ✗ {model_name} training failed: {str(e)}")
                continue
        
        print(f"\n   ✓ Successfully trained {len(self.trained_models)} models")
    
    def evaluate_models(self, X_train, y_train, X_test, y_test):
        """Evaluate all trained models"""
        print(f"\n3. Evaluating Models:")
        
        results = []
        
        for model_name, model in self.trained_models.items():
            try:
                # Make predictions
                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)
                
                # Calculate metrics
                train_mae = mean_absolute_error(y_train, y_train_pred)
                test_mae = mean_absolute_error(y_test, y_test_pred)
                
                train_mse = mean_squared_error(y_train, y_train_pred)
                test_mse = mean_squared_error(y_test, y_test_pred)
                
                train_rmse = np.sqrt(train_mse)
                test_rmse = np.sqrt(test_mse)
                
                train_r2 = r2_score(y_train, y_train_pred)
                test_r2 = r2_score(y_test, y_test_pred)
                
                # Calculate MAPE (Mean Absolute Percentage Error)
                def calculate_mape(y_true, y_pred):
                    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
                
                try:
                    train_mape = calculate_mape(y_train, y_train_pred)
                    test_mape = calculate_mape(y_test, y_test_pred)
                except:
                    train_mape = np.nan
                    test_mape = np.nan
                
                # Store results
                model_result = {
                    'Model': model_name,
                    'Train_MAE': train_mae,
                    'Test_MAE': test_mae,
                    'Train_MSE': train_mse,
                    'Test_MSE': test_mse,
                    'Train_RMSE': train_rmse,
                    'Test_RMSE': test_rmse,
                    'Train_R2': train_r2,
                    'Test_R2': test_r2,
                    'Train_MAPE': train_mape,
                    'Test_MAPE': test_mape,
                    'Overfitting': train_r2 - test_r2  # Measure of overfitting
                }
                
                results.append(model_result)
                self.model_results[model_name] = model_result
                
            except Exception as e:
                print(f"   ✗ {model_name} evaluation failed: {str(e)}")
                continue
        
        # Create results DataFrame
        results_df = pd.DataFrame(results)
        
        # Display results
        print("\n   Model Performance Summary:")
        print("   " + "="*80)
        
        # Sort by Test R2 score (descending)
        results_df_sorted = results_df.sort_values('Test_R2', ascending=False)
        
        print(f"   {'Model':<20} {'Test_R2':<10} {'Test_RMSE':<12} {'Test_MAE':<12} {'Overfitting':<12}")
        print("   " + "-"*80)
        
        for _, row in results_df_sorted.iterrows():
            print(f"   {row['Model']:<20} {row['Test_R2']:<10.4f} {row['Test_RMSE']:<12.4f} "
                  f"{row['Test_MAE']:<12.4f} {row['Overfitting']:<12.4f}")
        
        return results_df_sorted
    
    def get_best_model(self, metric='Test_R2'):
        """Get the best performing model"""
        if not self.model_results:
            print("No model results available")
            return None, None
        
        # Find best model based on metric
        if metric in ['Test_R2', 'Train_R2']:
            best_model_name = max(self.model_results.keys(), 
                                key=lambda x: self.model_results[x][metric])
        else:  # For error metrics (lower is better)
            best_model_name = min(self.model_results.keys(), 
                                key=lambda x: self.model_results[x][metric])
        
        best_model = self.trained_models[best_model_name]
        best_results = self.model_results[best_model_name]
        
        print(f"\n4. Best Model Selection (based on {metric}):")
        print(f"   Best Model: {best_model_name}")
        print(f"   {metric}: {best_results[metric]:.4f}")
        print(f"   Test R²: {best_results['Test_R2']:.4f}")
        print(f"   Test RMSE: {best_results['Test_RMSE']:.4f}")
        print(f"   Test MAE: {best_results['Test_MAE']:.4f}")
        
        return best_model, best_model_name
    
    def analyze_feature_importance(self, best_model, best_model_name, feature_names):
        """Analyze feature importance for tree-based models"""
        print(f"\n5. Feature Importance Analysis ({best_model_name}):")
        
        try:
            # Get feature importance based on model type
            if hasattr(best_model, 'feature_importances_'):
                # Tree-based models
                importances = best_model.feature_importances_
                feature_importance = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                }).sort_values('Importance', ascending=False)
                
                print("   Top 10 Most Important Features:")
                for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
                    print(f"     {i:2d}. {row['Feature']:<25} {row['Importance']:.4f}")
                
                return feature_importance
                
            elif hasattr(best_model, 'coef_'):
                # Linear models
                coefficients = np.abs(best_model.coef_)
                feature_importance = pd.DataFrame({
                    'Feature': feature_names,
                    'Coefficient': best_model.coef_,
                    'Abs_Coefficient': coefficients
                }).sort_values('Abs_Coefficient', ascending=False)
                
                print("   Top 10 Features by Coefficient Magnitude:")
                for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
                    print(f"     {i:2d}. {row['Feature']:<25} {row['Coefficient']:8.4f}")
                
                return feature_importance
            
            else:
                print("   Feature importance not available for this model type")
                return None
                
        except Exception as e:
            print(f"   Error analyzing feature importance: {str(e)}")
            return None
    
    def save_models_and_results(self, results_df, best_model, best_model_name, output_dir="models"):
        """Save trained models and results"""
        print(f"\n6. Saving Models and Results:")
        
        import os
        import pickle
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save all trained models
        for model_name, model in self.trained_models.items():
            model_filename = f"{output_dir}/{model_name.replace(' ', '_').lower()}_model.pkl"
            with open(model_filename, 'wb') as f:
                pickle.dump(model, f)
        
        print(f"   ✓ Saved {len(self.trained_models)} models to {output_dir}/")
        
        # Save best model separately
        best_model_filename = f"{output_dir}/best_model.pkl"
        with open(best_model_filename, 'wb') as f:
            pickle.dump(best_model, f)
        print(f"   ✓ Best model ({best_model_name}) saved to {best_model_filename}")
        
        # Save results
        results_df.to_csv(f"{output_dir}/model_results.csv", index=False)
        print(f"   ✓ Results saved to {output_dir}/model_results.csv")
        
        # Save model metadata
        metadata = {
            'best_model_name': best_model_name,
            'best_model_metrics': self.model_results[best_model_name],
            'all_models': list(self.trained_models.keys()),
            'training_timestamp': pd.Timestamp.now().isoformat()
        }
        
        import json
        with open(f"{output_dir}/model_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"   ✓ Metadata saved to {output_dir}/model_metadata.json")

if __name__ == "__main__":
    # Load preprocessed data
    X_train = pd.read_csv("data/X_train.csv")
    X_test = pd.read_csv("data/X_test.csv")
    y_train = pd.read_csv("data/y_train.csv").iloc[:, 0]  # Convert to Series
    y_test = pd.read_csv("data/y_test.csv").iloc[:, 0]    # Convert to Series
    
    # Train and evaluate models
    trainer = ModelTrainer()
    trainer.initialize_models()
    trainer.train_models(X_train, y_train)
    results_df = trainer.evaluate_models(X_train, y_train, X_test, y_test)
    best_model, best_model_name = trainer.get_best_model()
    
    if best_model is not None:
        trainer.analyze_feature_importance(best_model, best_model_name, X_train.columns)
        trainer.save_models_and_results(results_df, best_model, best_model_name)