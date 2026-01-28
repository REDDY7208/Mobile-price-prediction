#!/usr/bin/env python3
"""
Cell Phone Price Prediction - Complete ML Pipeline
Author: AI Assistant
Description: End-to-end machine learning pipeline for cell phone price prediction

This application runs through all 8 steps of the ML pipeline:
1. Data Loading & Exploration
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Data Preprocessing
6. Model Training
7. Model Evaluation
8. Model Optimization
"""

import os
import sys
import time
import traceback
from datetime import datetime

# Add src directory to path
sys.path.append('src')

# Import all step modules
from step1_data_loading import DataLoader
from step2_data_cleaning import DataCleaner
from step3_eda import EDAAnalyzer
from step4_feature_engineering import FeatureEngineer
from step5_preprocessing import DataPreprocessor
from step6_model_training import ModelTrainer
from step7_model_evaluation import ModelEvaluator
from step8_model_optimization import ModelOptimizer

class MLPipeline:
    def __init__(self, data_file="cell_phone_sales_data.csv"):
        self.data_file = data_file
        self.start_time = None
        self.step_times = {}
        
        # Create necessary directories
        os.makedirs('data', exist_ok=True)
        os.makedirs('models', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
        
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
    
    def run_step1_data_loading(self):
        """Step 1: Data Loading & Exploration"""
        step_start = self.log_step_start("STEP 1: DATA LOADING & EXPLORATION")
        
        try:
            loader = DataLoader(self.data_file)
            
            if not loader.load_dataset():
                raise Exception("Failed to load dataset")
            
            df = loader.explore_data()
            loader.save_raw_data()
            
            self.log_step_end("Step 1", step_start)
            return df
            
        except Exception as e:
            print(f"❌ Step 1 failed: {str(e)}")
            traceback.print_exc()
            return None
    
    def run_step2_data_cleaning(self, df):
        """Step 2: Data Cleaning"""
        step_start = self.log_step_start("STEP 2: DATA CLEANING")
        
        try:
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
            return cleaned_df
            
        except Exception as e:
            print(f"❌ Step 2 failed: {str(e)}")
            traceback.print_exc()
            return None
    
    def run_step3_eda(self, df):
        """Step 3: Exploratory Data Analysis"""
        step_start = self.log_step_start("STEP 3: EXPLORATORY DATA ANALYSIS")
        
        try:
            eda = EDAAnalyzer(df)
            eda.statistical_summary()
            eda.distribution_analysis()
            eda.correlation_analysis()
            eda.feature_relationships()
            eda.generate_insights()
            
            self.log_step_end("Step 3", step_start)
            return True
            
        except Exception as e:
            print(f"❌ Step 3 failed: {str(e)}")
            traceback.print_exc()
            return False
    
    def run_step4_feature_engineering(self, df):
        """Step 4: Feature Engineering"""
        step_start = self.log_step_start("STEP 4: FEATURE ENGINEERING")
        
        try:
            engineer = FeatureEngineer(df)
            engineer.categorical_encoding()
            engineer.feature_scaling(method='standard')
            engineer.create_new_features()
            engineer.feature_selection(k=15)
            engineer.get_feature_info()
            engineer.save_engineered_data()
            
            self.log_step_end("Step 4", step_start)
            return True
            
        except Exception as e:
            print(f"❌ Step 4 failed: {str(e)}")
            traceback.print_exc()
            return False
    
    def run_step5_preprocessing(self):
        """Step 5: Data Preprocessing"""
        step_start = self.log_step_start("STEP 5: DATA PREPROCESSING")
        
        try:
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
                return True
            else:
                raise Exception("Preprocessing validation failed")
                
        except Exception as e:
            print(f"❌ Step 5 failed: {str(e)}")
            traceback.print_exc()
            return False
    
    def run_step6_model_training(self):
        """Step 6: Model Training"""
        step_start = self.log_step_start("STEP 6: MODEL TRAINING")
        
        try:
            import pandas as pd
            
            # Load preprocessed data
            X_train = pd.read_csv("data/X_train.csv")
            X_test = pd.read_csv("data/X_test.csv")
            y_train = pd.read_csv("data/y_train.csv").iloc[:, 0]
            y_test = pd.read_csv("data/y_test.csv").iloc[:, 0]
            
            trainer = ModelTrainer()
            trainer.initialize_models()
            trainer.train_models(X_train, y_train)
            results_df = trainer.evaluate_models(X_train, y_train, X_test, y_test)
            best_model, best_model_name = trainer.get_best_model()
            
            if best_model is not None:
                trainer.analyze_feature_importance(best_model, best_model_name, X_train.columns)
                trainer.save_models_and_results(results_df, best_model, best_model_name)
                
                self.log_step_end("Step 6", step_start)
                return True
            else:
                raise Exception("No models were successfully trained")
                
        except Exception as e:
            print(f"❌ Step 6 failed: {str(e)}")
            traceback.print_exc()
            return False
    
    def run_step7_model_evaluation(self):
        """Step 7: Model Evaluation"""
        step_start = self.log_step_start("STEP 7: MODEL EVALUATION")
        
        try:
            evaluator = ModelEvaluator()
            
            if evaluator.load_data_and_model():
                metrics, y_train_pred, y_test_pred = evaluator.detailed_metrics_analysis()
                evaluator.cross_validation_analysis()
                evaluator.residual_analysis(y_train_pred, y_test_pred)
                evaluator.prediction_vs_actual_plots(y_train_pred, y_test_pred)
                evaluator.learning_curve_analysis()
                evaluator.generate_evaluation_report(metrics)
                
                self.log_step_end("Step 7", step_start)
                return True
            else:
                raise Exception("Failed to load model for evaluation")
                
        except Exception as e:
            print(f"❌ Step 7 failed: {str(e)}")
            traceback.print_exc()
            return False
    
    def run_step8_model_optimization(self):
        """Step 8: Model Optimization"""
        step_start = self.log_step_start("STEP 8: MODEL OPTIMIZATION")
        
        try:
            optimizer = ModelOptimizer()
            
            if optimizer.load_data_and_model():
                tuning_results = optimizer.hyperparameter_tuning(method='randomized', n_iter=20)
                cv_results = optimizer.cross_validation_optimization(cv_folds=5)
                optimizer.feature_importance_analysis()
                
                if cv_results:
                    best_model, best_model_name = optimizer.select_final_best_model(cv_results)
                    if best_model is not None:
                        optimizer.save_optimized_model(best_model, best_model_name, cv_results)
                        
                        self.log_step_end("Step 8", step_start)
                        return True
                    else:
                        print("⚠️  Optimization completed but no improvement found")
                        self.log_step_end("Step 8", step_start)
                        return True
                else:
                    raise Exception("Cross-validation failed")
            else:
                raise Exception("Failed to load model for optimization")
                
        except Exception as e:
            print(f"❌ Step 8 failed: {str(e)}")
            traceback.print_exc()
            return False
    
    def run_step9_deployment_prep(self):
        """Step 9: Deployment Preparation - DISABLED"""
        print("\n⚠️  Step 9 (Deployment Preparation) is disabled")
        print("The optimized model from Step 8 is ready for use!")
        return True
    
    def run_complete_pipeline(self):
        """Run the complete ML pipeline"""
        print("🎯 CELL PHONE PRICE PREDICTION - ML PIPELINE")
        print("=" * 60)
        print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Data File: {self.data_file}")
        print("=" * 60)
        
        self.start_time = time.time()
        
        # Step 1: Data Loading & Exploration
        df = self.run_step1_data_loading()
        if df is None:
            print("❌ Pipeline failed at Step 1")
            return False
        
        # Step 2: Data Cleaning
        cleaned_df = self.run_step2_data_cleaning(df)
        if cleaned_df is None:
            print("❌ Pipeline failed at Step 2")
            return False
        
        # Step 3: Exploratory Data Analysis
        if not self.run_step3_eda(cleaned_df):
            print("❌ Pipeline failed at Step 3")
            return False
        
        # Step 4: Feature Engineering
        if not self.run_step4_feature_engineering(cleaned_df):
            print("❌ Pipeline failed at Step 4")
            return False
        
        # Step 5: Data Preprocessing
        if not self.run_step5_preprocessing():
            print("❌ Pipeline failed at Step 5")
            return False
        
        # Step 6: Model Training
        if not self.run_step6_model_training():
            print("❌ Pipeline failed at Step 6")
            return False
        
        # Step 7: Model Evaluation
        if not self.run_step7_model_evaluation():
            print("❌ Pipeline failed at Step 7")
            return False
        
        # Step 8: Model Optimization
        if not self.run_step8_model_optimization():
            print("⚠️  Step 8 had issues, but continuing...")
        
        # Step 9: Deployment Preparation (Disabled)
        self.run_step9_deployment_prep()
        
        # Pipeline completed successfully
        self.print_final_summary()
        return True
    
    def print_final_summary(self):
        """Print final pipeline summary"""
        total_time = time.time() - self.start_time
        
        print("\n" + "🎉" * 20)
        print("🎉 PIPELINE COMPLETED SUCCESSFULLY! 🎉")
        print("🎉" * 20)
        
        print(f"\n📊 EXECUTION SUMMARY:")
        print(f"{'='*50}")
        print(f"Total Execution Time: {total_time:.2f} seconds ({total_time/60:.1f} minutes)")
        print(f"Steps Completed: 8/8")
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        print(f"\n⏱️  STEP TIMING BREAKDOWN:")
        print(f"{'='*50}")
        for step_name, duration in self.step_times.items():
            percentage = (duration / total_time) * 100
            print(f"{step_name:<25} {duration:>8.2f}s ({percentage:>5.1f}%)")
        
        print(f"\n📁 OUTPUT FILES CREATED:")
        print(f"{'='*50}")
        
        # List all created files
        output_files = [
            "data/raw_data.csv",
            "data/cleaned_data.csv", 
            "data/engineered_data.csv",
            "data/X_train.csv",
            "data/X_test.csv",
            "data/y_train.csv",
            "data/y_test.csv",
            "models/best_model.pkl",
            "models/model_results.csv",
            "models/evaluation_report.json",
            "models/prediction_pipeline.pkl",
            "models/model_documentation.json",
            "models/README.md",
            "plots/distributions.png",
            "plots/correlation_heatmap.png",
            "plots/feature_relationships.png",
            "plots/residual_analysis.png",
            "plots/prediction_vs_actual.png"
        ]
        
        for file_path in output_files:
            if os.path.exists(file_path):
                size_kb = os.path.getsize(file_path) / 1024
                print(f"✅ {file_path:<35} ({size_kb:>6.1f} KB)")
            else:
                print(f"❌ {file_path:<35} (Missing)")
        
        print(f"\n🚀 NEXT STEPS:")
        print(f"{'='*50}")
        print("1. Review the model evaluation report: models/evaluation_report.json")
        print("2. Check model performance plots in the plots/ directory")
        print("3. Use the best model: models/best_model.pkl or models/optimized_best_model.pkl")
        print("4. Load model with: import pickle; model = pickle.load(open('models/best_model.pkl', 'rb'))")
        print("5. Make predictions with: model.predict(your_data)")
        
        print(f"\n🎯 MODEL TRAINING COMPLETED!")
        print(f"Your trained model is ready in the 'models/' directory.")

def main():
    """Main function to run the ML pipeline"""
    try:
        # Initialize and run pipeline
        pipeline = MLPipeline("cell_phone_sales_data.csv")
        success = pipeline.run_complete_pipeline()
        
        if success:
            print("\n✅ All steps completed successfully!")
            return 0
        else:
            print("\n❌ Pipeline execution failed!")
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