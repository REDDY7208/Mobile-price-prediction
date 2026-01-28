#!/usr/bin/env python3
"""
MLOps-Enhanced ML Pipeline for Cell Phone Price Prediction
"""

import os
import sys
import time
import traceback
from datetime import datetime
import yaml

# Add src directory to path
sys.path.append('src')

# Import original pipeline components
from step1_data_loading import DataLoader
from step2_data_cleaning import DataCleaner
from step3_eda import EDAAnalyzer
from step4_feature_engineering import FeatureEngineer
from step5_preprocessing import DataPreprocessor
from step6_model_training import ModelTrainer
from step7_model_evaluation import ModelEvaluator
from step8_model_optimization import ModelOptimizer

# Import MLOps components
from mlops.experiment_tracking import ExperimentManager
from mlops.model_registry import ModelRegistry
from mlops.model_monitoring import DataDriftDetector, ModelPerformanceMonitor

class MLOpsPipeline:
    def __init__(self, config_path="config/config.yaml"):
        """Initialize MLOps-enhanced pipeline"""
        
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.data_file = self.config['data']['raw_data_path']
        self.start_time = None
        self.step_times = {}
        
        # Initialize MLOps components
        self.experiment_manager = ExperimentManager()
        self.model_registry = ModelRegistry()
        
        # Create necessary directories
        os.makedirs('data', exist_ok=True)
        os.makedirs('models', exist_ok=True)
        os.makedirs('models/registry', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
        os.makedirs('monitoring', exist_ok=True)
        
        print("🚀 MLOps-Enhanced Pipeline Initialized")
        print(f"📋 Project: {self.config['project']['name']}")
        print(f"🔬 Experiment tracking enabled")
        print(f"📦 Model registry enabled")
    
    def log_step_start(self, step_name):
        """Log the start of a pipeline step"""
        print(f"\n{'='*60}")
        print(f"🚀 STARTING: {step_name}")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}")
        return time.time()
    
    def log_step_end(self, step_name, start_time):
        """Log the end of a pipeline step"""
        end_time = time.time()
        duration = end_time - start_time
        self.step_times[step_name] = duration
        
        print(f"\n{'='*60}")
        print(f"✅ COMPLETED: {step_name}")
        print(f"Duration: {duration:.2f} seconds")
        print(f"{'='*60}")
        
        return end_time
    
    def run_data_pipeline(self):
        """Run data loading, cleaning, EDA, and feature engineering"""
        print("\n🔄 RUNNING DATA PIPELINE")
        
        # Step 1: Data Loading
        step_start = self.log_step_start("STEP 1: DATA LOADING")
        loader = DataLoader(self.data_file)
        if not loader.load_dataset():
            raise Exception("Failed to load dataset")
        df = loader.explore_data()
        loader.save_raw_data()
        self.log_step_end("Step 1", step_start)
        
        # Step 2: Data Cleaning
        step_start = self.log_step_start("STEP 2: DATA CLEANING")
        cleaner = DataCleaner(df)
        cleaner.handle_missing_values()
        cleaner.remove_duplicates()
        cleaner.detect_outliers()
        cleaner.handle_outliers(method='cap')
        cleaner.convert_data_types()
        cleaner.fix_inconsistent_data()
        cleaned_df = cleaner.get_cleaned_data()
        cleaner.save_cleaned_data()
        self.log_step_end("Step 2", step_start)
        
        # Step 3: EDA
        step_start = self.log_step_start("STEP 3: EDA")
        eda = EDAAnalyzer(cleaned_df)
        eda.statistical_summary()
        eda.distribution_analysis()
        eda.correlation_analysis()
        eda.feature_relationships()
        eda.generate_insights()
        self.log_step_end("Step 3", step_start)
        
        # Step 4: Feature Engineering
        step_start = self.log_step_start("STEP 4: FEATURE ENGINEERING")
        engineer = FeatureEngineer(cleaned_df)
        engineer.categorical_encoding()
        engineer.feature_scaling(method='standard')
        engineer.create_new_features()
        engineer.feature_selection(k=self.config['model']['feature_selection_k'])
        engineer.get_feature_info()
        engineer.save_engineered_data()
        self.log_step_end("Step 4", step_start)
        
        # Step 5: Preprocessing
        step_start = self.log_step_start("STEP 5: PREPROCESSING")
        import pandas as pd
        df = pd.read_csv("data/engineered_data.csv")
        preprocessor = DataPreprocessor(df)
        X, y, target_col = preprocessor.prepare_features_target()
        X = preprocessor.handle_categorical_variables(X)
        X = preprocessor.apply_final_scaling(X, method='standard')
        X_train, X_test, y_train, y_test = preprocessor.train_test_split_data(X, y)
        
        if preprocessor.validate_preprocessing():
            preprocessor.save_preprocessed_data()
            self.log_step_end("Step 5", step_start)
            return X_train, X_test, y_train, y_test
        else:
            raise Exception("Preprocessing validation failed")
    
    def run_model_training_with_mlops(self, X_train, X_test, y_train, y_test):
        """Run model training with MLOps tracking"""
        print("\n🤖 RUNNING MODEL TRAINING WITH MLOPS")
        
        step_start = self.log_step_start("STEP 6: MODEL TRAINING (MLOps)")
        
        # Initialize trainer
        trainer = ModelTrainer()
        trainer.initialize_models()
        
        # Train models with experiment tracking
        best_model = None
        best_model_name = None
        best_score = -float('inf')
        experiment_results = []
        
        for model_name, model in trainer.models.items():
            print(f"\n🔬 Training {model_name} with MLflow tracking...")
            
            # Run experiment with MLflow
            result = self.experiment_manager.run_experiment(
                model=model,
                model_name=model_name,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                run_name=f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            
            if result:
                experiment_results.append(result)
                
                # Track best model
                test_r2 = result['test_metrics']['test_r2']
                if test_r2 > best_score:
                    best_score = test_r2
                    best_model = result['model']
                    best_model_name = model_name
        
        if best_model is None:
            raise Exception("No models were successfully trained")
        
        # Register best model in registry
        best_result = next(r for r in experiment_results if r['model'] == best_model)
        
        self.model_registry.register_model(
            model=best_model,
            model_name=best_model_name,
            version="1.0",
            metrics=best_result['test_metrics'],
            description=f"Best performing {best_model_name} model",
            stage="staging"
        )
        
        self.log_step_end("Step 6", step_start)
        return best_model, best_model_name, experiment_results
    
    def run_model_evaluation_with_monitoring(self, best_model, best_model_name, X_test, y_test):
        """Run model evaluation with monitoring setup"""
        print("\n📊 RUNNING MODEL EVALUATION WITH MONITORING")
        
        step_start = self.log_step_start("STEP 7: MODEL EVALUATION (MLOps)")
        
        # Traditional evaluation
        evaluator = ModelEvaluator()
        if evaluator.load_data_and_model():
            metrics, y_train_pred, y_test_pred = evaluator.detailed_metrics_analysis()
            evaluator.cross_validation_analysis()
            evaluator.residual_analysis(y_train_pred, y_test_pred)
            evaluator.prediction_vs_actual_plots(y_train_pred, y_test_pred)
            evaluator.learning_curve_analysis()
            evaluator.generate_evaluation_report(metrics)
        
        # Initialize monitoring
        monitor = ModelPerformanceMonitor(best_model, best_model_name)
        
        # Make predictions for monitoring
        y_pred = best_model.predict(X_test)
        
        # Log initial performance
        monitor.log_performance(X_test, y_test, y_pred)
        
        # Setup drift detection
        import pandas as pd
        X_train = pd.read_csv("data/X_train.csv")
        drift_detector = DataDriftDetector(X_train)
        
        # Check for drift (using test data as example)
        drift_results = drift_detector.detect_drift(X_test)
        monitor.log_drift(drift_results)
        
        # Generate monitoring report
        report = monitor.generate_monitoring_report()
        
        self.log_step_end("Step 7", step_start)
        return monitor, drift_detector
    
    def run_model_optimization_with_registry(self, best_model_name):
        """Run model optimization and update registry"""
        print("\n⚡ RUNNING MODEL OPTIMIZATION WITH REGISTRY")
        
        step_start = self.log_step_start("STEP 8: MODEL OPTIMIZATION (MLOps)")
        
        # Traditional optimization
        optimizer = ModelOptimizer()
        if optimizer.load_data_and_model():
            tuning_results = optimizer.hyperparameter_tuning(method='randomized', n_iter=20)
            cv_results = optimizer.cross_validation_optimization(cv_folds=5)
            optimizer.feature_importance_analysis()
            
            if cv_results:
                optimized_model, optimized_model_name = optimizer.select_final_best_model(cv_results)
                if optimized_model is not None:
                    optimizer.save_optimized_model(optimized_model, optimized_model_name, cv_results)
                    
                    # Register optimized model
                    import pandas as pd
                    X_test = pd.read_csv("data/X_test.csv")
                    y_test = pd.read_csv("data/y_test.csv").iloc[:, 0]
                    y_pred = optimized_model.predict(X_test)
                    
                    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
                    import numpy as np
                    
                    optimized_metrics = {
                        'test_r2': r2_score(y_test, y_pred),
                        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                        'test_mae': mean_absolute_error(y_test, y_pred),
                        'test_mape': np.mean(np.abs((y_test - y_pred) / y_test)) * 100
                    }
                    
                    self.model_registry.register_model(
                        model=optimized_model,
                        model_name=optimized_model_name,
                        version="2.0",
                        metrics=optimized_metrics,
                        description=f"Optimized {optimized_model_name} model with hyperparameter tuning",
                        stage="staging"
                    )
                    
                    # Promote to production if better
                    original_model, _ = self.model_registry.load_model(best_model_name, version="1.0")
                    y_pred_original = original_model.predict(X_test)
                    original_r2 = r2_score(y_test, y_pred_original)
                    
                    if optimized_metrics['test_r2'] > original_r2:
                        self.model_registry.promote_to_production(optimized_model_name, "2.0")
                        print(f"🚀 Promoted {optimized_model_name} v2.0 to production!")
        
        self.log_step_end("Step 8", step_start)
    
    def run_complete_mlops_pipeline(self):
        """Run the complete MLOps-enhanced pipeline"""
        print("🎯 CELL PHONE PRICE PREDICTION - MLOps PIPELINE")
        print("=" * 60)
        print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Project: {self.config['project']['name']}")
        print("=" * 60)
        
        self.start_time = time.time()
        
        try:
            # Data pipeline
            X_train, X_test, y_train, y_test = self.run_data_pipeline()
            
            # Model training with MLOps
            best_model, best_model_name, experiment_results = self.run_model_training_with_mlops(
                X_train, X_test, y_train, y_test
            )
            
            # Model evaluation with monitoring
            monitor, drift_detector = self.run_model_evaluation_with_monitoring(
                best_model, best_model_name, X_test, y_test
            )
            
            # Model optimization with registry
            self.run_model_optimization_with_registry(best_model_name)
            
            # Final summary
            self.print_mlops_summary()
            
            return True
            
        except Exception as e:
            print(f"❌ MLOps Pipeline failed: {str(e)}")
            traceback.print_exc()
            return False
    
    def print_mlops_summary(self):
        """Print MLOps pipeline summary"""
        total_time = time.time() - self.start_time
        
        print("\n" + "🎉" * 20)
        print("🎉 MLOps PIPELINE COMPLETED! 🎉")
        print("🎉" * 20)
        
        print(f"\n📊 EXECUTION SUMMARY:")
        print(f"{'='*50}")
        print(f"Total Execution Time: {total_time:.2f} seconds ({total_time/60:.1f} minutes)")
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        print(f"\n🔬 MLOps FEATURES ENABLED:")
        print(f"{'='*50}")
        print("✅ Experiment tracking with MLflow")
        print("✅ Model registry with versioning")
        print("✅ Model monitoring and drift detection")
        print("✅ Performance tracking")
        print("✅ Automated model promotion")
        
        print(f"\n📦 MODEL REGISTRY:")
        print(f"{'='*50}")
        self.model_registry.list_models()
        
        print(f"\n🚀 NEXT STEPS:")
        print(f"{'='*50}")
        print("1. View MLflow UI: mlflow ui --backend-store-uri sqlite:///mlflow.db")
        print("2. Start API server: python src/mlops/api.py")
        print("3. Run tests: pytest tests/")
        print("4. Deploy with Docker: docker-compose up")
        print("5. Monitor model performance in monitoring/ directory")

def main():
    """Main function to run the MLOps pipeline"""
    try:
        # Initialize and run MLOps pipeline
        pipeline = MLOpsPipeline("config/config.yaml")
        success = pipeline.run_complete_mlops_pipeline()
        
        if success:
            print("\n✅ MLOps Pipeline completed successfully!")
            return 0
        else:
            print("\n❌ MLOps Pipeline execution failed!")
            return 1
            
    except KeyboardInterrupt:
        print("\n⚠️  Pipeline interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)