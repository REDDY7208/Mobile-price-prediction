import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import warnings
warnings.filterwarnings('ignore')

class ModelOptimizer:
    def __init__(self):
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.best_model = None
        self.best_model_name = None
        self.optimized_models = {}
        
    def load_data_and_model(self):
        """Load data and current best model"""
        print("=" * 50)
        print("STEP 8: MODEL OPTIMIZATION")
        print("=" * 50)
        
        print("\n1. Loading Data and Current Best Model:")
        
        # Load data
        self.X_train = pd.read_csv("data/X_train.csv")
        self.X_test = pd.read_csv("data/X_test.csv")
        self.y_train = pd.read_csv("data/y_train.csv").iloc[:, 0]
        self.y_test = pd.read_csv("data/y_test.csv").iloc[:, 0]
        
        print(f"   ✓ Data loaded: {self.X_train.shape[0]} training samples")
        
        # Load current best model
        try:
            with open("models/best_model.pkl", "rb") as f:
                self.best_model = pickle.load(f)
            
            import json
            with open("models/model_metadata.json", "r") as f:
                metadata = json.load(f)
                self.best_model_name = metadata['best_model_name']
            
            print(f"   ✓ Current best model: {self.best_model_name}")
            
            # Get baseline performance
            baseline_score = r2_score(self.y_test, self.best_model.predict(self.X_test))
            print(f"   ✓ Baseline R² score: {baseline_score:.4f}")
            
            return True
            
        except Exception as e:
            print(f"   ✗ Error loading model: {str(e)}")
            return False
    
    def hyperparameter_tuning(self, method='grid', n_iter=50):
        """Perform hyperparameter tuning for multiple models"""
        print(f"\n2. Hyperparameter Tuning (method: {method}):")
        
        # Define parameter grids for different models
        param_grids = {
            'Random Forest': {
                'model': RandomForestRegressor(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None]
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            'Ridge Regression': {
                'model': Ridge(random_state=42),
                'params': {
                    'alpha': [0.1, 1.0, 10.0, 100.0, 1000.0],
                    'solver': ['auto', 'svd', 'cholesky', 'lsqr']
                }
            },
            'Lasso Regression': {
                'model': Lasso(random_state=42, max_iter=2000),
                'params': {
                    'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
                    'selection': ['cyclic', 'random']
                }
            },
            'SVR': {
                'model': SVR(),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                    'kernel': ['rbf', 'poly', 'sigmoid']
                }
            }
        }
        
        # Add XGBoost if available
        try:
            param_grids['XGBoost'] = {
                'model': xgb.XGBRegressor(random_state=42, eval_metric='rmse'),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'min_child_weight': [1, 3, 5],
                    'subsample': [0.8, 0.9, 1.0],
                    'colsample_bytree': [0.8, 0.9, 1.0]
                }
            }
        except:
            pass
        
        # Add LightGBM if available
        try:
            param_grids['LightGBM'] = {
                'model': lgb.LGBMRegressor(random_state=42, verbose=-1),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7, -1],
                    'num_leaves': [31, 50, 100],
                    'min_child_samples': [20, 30, 50],
                    'subsample': [0.8, 0.9, 1.0]
                }
            }
        except:
            pass
        
        # Perform hyperparameter tuning
        tuning_results = {}
        
        for model_name, config in param_grids.items():
            print(f"\n   Tuning {model_name}...")
            
            try:
                if method == 'grid':
                    search = GridSearchCV(
                        config['model'], 
                        config['params'],
                        cv=5,
                        scoring='r2',
                        n_jobs=-1,
                        verbose=0
                    )
                else:  # randomized search
                    search = RandomizedSearchCV(
                        config['model'],
                        config['params'],
                        n_iter=n_iter,
                        cv=5,
                        scoring='r2',
                        n_jobs=-1,
                        random_state=42,
                        verbose=0
                    )
                
                # Fit the search
                search.fit(self.X_train, self.y_train)
                
                # Store results
                tuning_results[model_name] = {
                    'best_model': search.best_estimator_,
                    'best_params': search.best_params_,
                    'best_cv_score': search.best_score_,
                    'test_score': r2_score(self.y_test, search.best_estimator_.predict(self.X_test))
                }
                
                print(f"     ✓ Best CV R²: {search.best_score_:.4f}")
                print(f"     ✓ Test R²: {tuning_results[model_name]['test_score']:.4f}")
                
            except Exception as e:
                print(f"     ✗ Tuning failed: {str(e)}")
                continue
        
        self.optimized_models = tuning_results
        return tuning_results
    
    def cross_validation_optimization(self, cv_folds=10):
        """Perform robust cross-validation for model selection"""
        print(f"\n3. Cross-Validation Optimization ({cv_folds}-fold):")
        
        if not self.optimized_models:
            print("   No optimized models available. Run hyperparameter tuning first.")
            return
        
        cv_results = {}
        
        # Combine train and test for more robust CV
        X_full = pd.concat([self.X_train, self.X_test], axis=0)
        y_full = pd.concat([self.y_train, self.y_test], axis=0)
        
        for model_name, model_info in self.optimized_models.items():
            print(f"\n   Evaluating {model_name}...")
            
            try:
                model = model_info['best_model']
                
                # Perform cross-validation
                cv_scores = cross_val_score(model, X_full, y_full, cv=cv_folds, scoring='r2')
                
                cv_results[model_name] = {
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'cv_scores': cv_scores,
                    'model': model
                }
                
                print(f"     CV R² Mean: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
                print(f"     CV Scores: {[f'{score:.3f}' for score in cv_scores]}")
                
            except Exception as e:
                print(f"     ✗ CV evaluation failed: {str(e)}")
                continue
        
        return cv_results
    
    def feature_importance_analysis(self):
        """Analyze feature importance across optimized models"""
        print("\n4. Feature Importance Analysis:")
        
        if not self.optimized_models:
            print("   No optimized models available.")
            return
        
        feature_importance_summary = {}
        
        for model_name, model_info in self.optimized_models.items():
            model = model_info['best_model']
            
            try:
                if hasattr(model, 'feature_importances_'):
                    # Tree-based models
                    importances = model.feature_importances_
                    feature_names = self.X_train.columns
                    
                    importance_df = pd.DataFrame({
                        'Feature': feature_names,
                        'Importance': importances
                    }).sort_values('Importance', ascending=False)
                    
                    feature_importance_summary[model_name] = importance_df
                    
                    print(f"\n   {model_name} - Top 5 Features:")
                    for i, (_, row) in enumerate(importance_df.head(5).iterrows(), 1):
                        print(f"     {i}. {row['Feature']:<20} {row['Importance']:.4f}")
                
                elif hasattr(model, 'coef_'):
                    # Linear models
                    coefficients = np.abs(model.coef_)
                    feature_names = self.X_train.columns
                    
                    coef_df = pd.DataFrame({
                        'Feature': feature_names,
                        'Abs_Coefficient': coefficients
                    }).sort_values('Abs_Coefficient', ascending=False)
                    
                    feature_importance_summary[model_name] = coef_df
                    
                    print(f"\n   {model_name} - Top 5 Features:")
                    for i, (_, row) in enumerate(coef_df.head(5).iterrows(), 1):
                        print(f"     {i}. {row['Feature']:<20} {row['Abs_Coefficient']:.4f}")
                
            except Exception as e:
                print(f"   ✗ Feature importance analysis failed for {model_name}: {str(e)}")
        
        return feature_importance_summary
    
    def select_final_best_model(self, cv_results):
        """Select the final best model based on CV performance"""
        print("\n5. Final Model Selection:")
        
        if not cv_results:
            print("   No CV results available.")
            return None, None
        
        # Sort models by CV mean score
        sorted_models = sorted(cv_results.items(), 
                             key=lambda x: x[1]['cv_mean'], 
                             reverse=True)
        
        print("   Model Ranking (by CV R² Score):")
        print("   " + "-"*60)
        
        for i, (model_name, results) in enumerate(sorted_models, 1):
            cv_mean = results['cv_mean']
            cv_std = results['cv_std']
            print(f"   {i}. {model_name:<20} {cv_mean:.4f} ± {cv_std:.4f}")
        
        # Select best model
        best_model_name, best_results = sorted_models[0]
        best_model = best_results['model']
        
        print(f"\n   🏆 Final Best Model: {best_model_name}")
        print(f"   CV R² Score: {best_results['cv_mean']:.4f} ± {best_results['cv_std']:.4f}")
        
        # Compare with original best model
        original_score = r2_score(self.y_test, self.best_model.predict(self.X_test))
        new_score = r2_score(self.y_test, best_model.predict(self.X_test))
        improvement = new_score - original_score
        
        print(f"\n   Performance Comparison:")
        print(f"   Original Model ({self.best_model_name}): {original_score:.4f}")
        print(f"   Optimized Model ({best_model_name}): {new_score:.4f}")
        print(f"   Improvement: {improvement:+.4f} ({improvement/original_score*100:+.2f}%)")
        
        return best_model, best_model_name
    
    def save_optimized_model(self, best_model, best_model_name, cv_results):
        """Save the optimized model and results"""
        print("\n6. Saving Optimized Model:")
        
        import os
        os.makedirs("models", exist_ok=True)
        
        # Save optimized best model
        with open("models/optimized_best_model.pkl", "wb") as f:
            pickle.dump(best_model, f)
        print(f"   ✓ Optimized model saved: models/optimized_best_model.pkl")
        
        # Save all optimized models
        for model_name, model_info in self.optimized_models.items():
            filename = f"models/optimized_{model_name.replace(' ', '_').lower()}.pkl"
            with open(filename, "wb") as f:
                pickle.dump(model_info['best_model'], f)
        
        print(f"   ✓ All optimized models saved ({len(self.optimized_models)} models)")
        
        # Save optimization results
        optimization_summary = {
            'final_best_model': best_model_name,
            'optimization_results': {},
            'hyperparameter_tuning': {},
            'cross_validation_results': {}
        }
        
        # Add tuning results
        for model_name, model_info in self.optimized_models.items():
            optimization_summary['hyperparameter_tuning'][model_name] = {
                'best_params': model_info['best_params'],
                'best_cv_score': model_info['best_cv_score'],
                'test_score': model_info['test_score']
            }
        
        # Add CV results
        for model_name, results in cv_results.items():
            optimization_summary['cross_validation_results'][model_name] = {
                'cv_mean': results['cv_mean'],
                'cv_std': results['cv_std'],
                'cv_scores': results['cv_scores'].tolist()
            }
        
        # Performance comparison
        original_score = r2_score(self.y_test, self.best_model.predict(self.X_test))
        new_score = r2_score(self.y_test, best_model.predict(self.X_test))
        
        optimization_summary['performance_comparison'] = {
            'original_model': self.best_model_name,
            'original_score': original_score,
            'optimized_model': best_model_name,
            'optimized_score': new_score,
            'improvement': new_score - original_score,
            'improvement_percentage': (new_score - original_score) / original_score * 100
        }
        
        # Save summary
        import json
        with open("models/optimization_summary.json", "w") as f:
            json.dump(optimization_summary, f, indent=2)
        print("   ✓ Optimization summary saved: models/optimization_summary.json")
        
        # Update model metadata
        metadata = {
            'best_model_name': best_model_name,
            'best_model_type': 'optimized',
            'optimization_timestamp': pd.Timestamp.now().isoformat(),
            'cv_score': cv_results[best_model_name]['cv_mean'],
            'test_score': new_score
        }
        
        with open("models/optimized_model_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        print("   ✓ Optimized model metadata saved")

if __name__ == "__main__":
    optimizer = ModelOptimizer()
    
    if optimizer.load_data_and_model():
        # Perform optimization
        tuning_results = optimizer.hyperparameter_tuning(method='randomized', n_iter=30)
        cv_results = optimizer.cross_validation_optimization(cv_folds=5)
        optimizer.feature_importance_analysis()
        
        if cv_results:
            best_model, best_model_name = optimizer.select_final_best_model(cv_results)
            if best_model is not None:
                optimizer.save_optimized_model(best_model, best_model_name, cv_results)