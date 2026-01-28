#!/usr/bin/env python3
"""
MLflow Experiment Tracking for Cell Phone Price Prediction
"""

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import yaml
import os
from datetime import datetime

class MLflowTracker:
    def __init__(self, config_path="config/config.yaml"):
        """Initialize MLflow tracking"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        # Set MLflow tracking URI
        mlflow.set_tracking_uri(self.config['mlflow']['tracking_uri'])
        
        # Set experiment
        experiment_name = self.config['mlflow']['experiment_name']
        mlflow.set_experiment(experiment_name)
        
        self.experiment = mlflow.get_experiment_by_name(experiment_name)
        print(f"🔬 MLflow experiment: {experiment_name}")
    
    def start_run(self, run_name=None):
        """Start MLflow run"""
        if run_name is None:
            run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.run = mlflow.start_run(run_name=run_name)
        return self.run
    
    def log_parameters(self, params):
        """Log parameters to MLflow"""
        for key, value in params.items():
            mlflow.log_param(key, value)
    
    def log_metrics(self, metrics):
        """Log metrics to MLflow"""
        for key, value in metrics.items():
            mlflow.log_metric(key, value)
    
    def log_model(self, model, model_name, signature=None):
        """Log model to MLflow"""
        if 'xgboost' in model_name.lower():
            mlflow.xgboost.log_model(model, "model", signature=signature)
        elif 'lightgbm' in model_name.lower():
            mlflow.lightgbm.log_model(model, "model", signature=signature)
        else:
            mlflow.sklearn.log_model(model, "model", signature=signature)
    
    def log_artifacts(self, artifact_path):
        """Log artifacts to MLflow"""
        if os.path.exists(artifact_path):
            mlflow.log_artifacts(artifact_path)
    
    def log_dataset_info(self, df):
        """Log dataset information"""
        mlflow.log_param("dataset_shape", f"{df.shape[0]}x{df.shape[1]}")
        mlflow.log_param("dataset_size_mb", f"{float(df.memory_usage(deep=True).sum() / 1024**2):.2f}")
        mlflow.log_param("missing_values", int(df.isnull().sum().sum()))
        
        # Log feature names (convert to string to avoid serialization issues)
        mlflow.log_param("features", str(list(df.columns)))
    
    def calculate_and_log_metrics(self, y_true, y_pred, prefix=""):
        """Calculate and log regression metrics"""
        metrics = {
            f"{prefix}mae": float(mean_absolute_error(y_true, y_pred)),
            f"{prefix}mse": float(mean_squared_error(y_true, y_pred)),
            f"{prefix}rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            f"{prefix}r2": float(r2_score(y_true, y_pred)),
            f"{prefix}mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
        }
        
        self.log_metrics(metrics)
        return metrics
    
    def end_run(self):
        """End MLflow run"""
        mlflow.end_run()
    
    def register_model(self, model_name, model_version=None):
        """Register model in MLflow Model Registry"""
        if model_version is None:
            model_version = "1"
        
        model_uri = f"runs:/{self.run.info.run_id}/model"
        registered_model = mlflow.register_model(
            model_uri=model_uri,
            name=model_name,
            tags={"version": model_version, "stage": "staging"}
        )
        
        return registered_model

class ExperimentManager:
    def __init__(self):
        self.tracker = MLflowTracker()
    
    def run_experiment(self, model, model_name, X_train, X_test, y_train, y_test, 
                      hyperparams=None, run_name=None):
        """Run complete experiment with MLflow tracking"""
        
        # Start MLflow run
        run = self.tracker.start_run(run_name)
        
        try:
            # Log parameters
            params = {
                "model_name": model_name,
                "train_size": len(X_train),
                "test_size": len(X_test),
                "n_features": X_train.shape[1]
            }
            
            if hyperparams:
                params.update(hyperparams)
            
            self.tracker.log_parameters(params)
            
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            
            # Log metrics
            train_metrics = self.tracker.calculate_and_log_metrics(
                y_train, y_train_pred, "train_"
            )
            test_metrics = self.tracker.calculate_and_log_metrics(
                y_test, y_test_pred, "test_"
            )
            
            # Calculate overfitting
            overfitting = train_metrics["train_r2"] - test_metrics["test_r2"]
            self.tracker.log_metrics({"overfitting": overfitting})
            
            # Log model
            self.tracker.log_model(model, model_name)
            
            # Log artifacts
            self.tracker.log_artifacts("plots/")
            
            print(f"✅ Experiment logged for {model_name}")
            print(f"   Test R²: {test_metrics['test_r2']:.4f}")
            print(f"   Test RMSE: {test_metrics['test_rmse']:.2f}")
            
            return {
                "run_id": run.info.run_id,
                "model": model,
                "train_metrics": train_metrics,
                "test_metrics": test_metrics
            }
            
        except Exception as e:
            print(f"❌ Experiment failed: {str(e)}")
            return None
        
        finally:
            self.tracker.end_run()