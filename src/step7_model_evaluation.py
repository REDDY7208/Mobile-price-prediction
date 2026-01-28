import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, learning_curve
import pickle
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    def __init__(self):
        self.best_model = None
        self.best_model_name = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data_and_model(self):
        """Load preprocessed data and best model"""
        print("=" * 50)
        print("STEP 7: MODEL EVALUATION")
        print("=" * 50)
        
        print("\n1. Loading Data and Best Model:")
        
        # Load data
        self.X_train = pd.read_csv("data/X_train.csv")
        self.X_test = pd.read_csv("data/X_test.csv")
        self.y_train = pd.read_csv("data/y_train.csv").iloc[:, 0]
        self.y_test = pd.read_csv("data/y_test.csv").iloc[:, 0]
        
        print(f"   ✓ Training data: {self.X_train.shape}")
        print(f"   ✓ Testing data: {self.X_test.shape}")
        
        # Load best model
        try:
            with open("models/best_model.pkl", "rb") as f:
                self.best_model = pickle.load(f)
            
            # Load metadata to get model name
            import json
            with open("models/model_metadata.json", "r") as f:
                metadata = json.load(f)
                self.best_model_name = metadata['best_model_name']
            
            print(f"   ✓ Best model loaded: {self.best_model_name}")
            
        except Exception as e:
            print(f"   ✗ Error loading model: {str(e)}")
            return False
        
        return True
    
    def detailed_metrics_analysis(self):
        """Calculate and display detailed regression metrics"""
        print("\n2. Detailed Metrics Analysis:")
        
        # Make predictions
        y_train_pred = self.best_model.predict(self.X_train)
        y_test_pred = self.best_model.predict(self.X_test)
        
        # Calculate comprehensive metrics
        metrics = {}
        
        # Mean Absolute Error (MAE)
        metrics['Train_MAE'] = mean_absolute_error(self.y_train, y_train_pred)
        metrics['Test_MAE'] = mean_absolute_error(self.y_test, y_test_pred)
        
        # Mean Squared Error (MSE)
        metrics['Train_MSE'] = mean_squared_error(self.y_train, y_train_pred)
        metrics['Test_MSE'] = mean_squared_error(self.y_test, y_test_pred)
        
        # Root Mean Squared Error (RMSE)
        metrics['Train_RMSE'] = np.sqrt(metrics['Train_MSE'])
        metrics['Test_RMSE'] = np.sqrt(metrics['Test_MSE'])
        
        # R² Score
        metrics['Train_R2'] = r2_score(self.y_train, y_train_pred)
        metrics['Test_R2'] = r2_score(self.y_test, y_test_pred)
        
        # Mean Absolute Percentage Error (MAPE)
        def calculate_mape(y_true, y_pred):
            return np.mean(np.abs((y_true - y_pred) / np.abs(y_true))) * 100
        
        try:
            metrics['Train_MAPE'] = calculate_mape(self.y_train, y_train_pred)
            metrics['Test_MAPE'] = calculate_mape(self.y_test, y_test_pred)
        except:
            metrics['Train_MAPE'] = np.nan
            metrics['Test_MAPE'] = np.nan
        
        # Mean Squared Logarithmic Error (MSLE) - for positive values
        def calculate_msle(y_true, y_pred):
            if np.any(y_true < 0) or np.any(y_pred < 0):
                return np.nan
            return np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)
        
        metrics['Train_MSLE'] = calculate_msle(self.y_train, y_train_pred)
        metrics['Test_MSLE'] = calculate_msle(self.y_test, y_test_pred)
        
        # Display metrics
        print(f"\n   Model: {self.best_model_name}")
        print("   " + "="*60)
        print(f"   {'Metric':<20} {'Training':<15} {'Testing':<15} {'Difference':<15}")
        print("   " + "-"*60)
        
        metric_pairs = [
            ('MAE', 'Train_MAE', 'Test_MAE'),
            ('MSE', 'Train_MSE', 'Test_MSE'),
            ('RMSE', 'Train_RMSE', 'Test_RMSE'),
            ('R²', 'Train_R2', 'Test_R2'),
            ('MAPE (%)', 'Train_MAPE', 'Test_MAPE'),
            ('MSLE', 'Train_MSLE', 'Test_MSLE')
        ]
        
        for metric_name, train_key, test_key in metric_pairs:
            train_val = metrics[train_key]
            test_val = metrics[test_key]
            diff = abs(train_val - test_val) if not np.isnan(train_val) and not np.isnan(test_val) else np.nan
            
            if not np.isnan(train_val):
                print(f"   {metric_name:<20} {train_val:<15.4f} {test_val:<15.4f} {diff:<15.4f}")
            else:
                print(f"   {metric_name:<20} {'N/A':<15} {'N/A':<15} {'N/A':<15}")
        
        return metrics, y_train_pred, y_test_pred
    
    def cross_validation_analysis(self, cv_folds=5):
        """Perform cross-validation analysis"""
        print(f"\n3. Cross-Validation Analysis ({cv_folds}-fold):")
        
        # Combine training and test data for CV
        X_full = pd.concat([self.X_train, self.X_test], axis=0)
        y_full = pd.concat([self.y_train, self.y_test], axis=0)
        
        # Perform cross-validation for different metrics
        cv_metrics = {}
        
        # R² Score
        r2_scores = cross_val_score(self.best_model, X_full, y_full, 
                                   cv=cv_folds, scoring='r2')
        cv_metrics['R2'] = r2_scores
        
        # Negative MAE (sklearn uses negative values for error metrics)
        mae_scores = -cross_val_score(self.best_model, X_full, y_full, 
                                     cv=cv_folds, scoring='neg_mean_absolute_error')
        cv_metrics['MAE'] = mae_scores
        
        # Negative RMSE
        rmse_scores = np.sqrt(-cross_val_score(self.best_model, X_full, y_full, 
                                              cv=cv_folds, scoring='neg_mean_squared_error'))
        cv_metrics['RMSE'] = rmse_scores
        
        # Display CV results
        print("   Cross-Validation Results:")
        print("   " + "-"*50)
        
        for metric_name, scores in cv_metrics.items():
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            print(f"   {metric_name:<10} Mean: {mean_score:8.4f} ± {std_score:6.4f}")
            print(f"   {'':<10} Folds: {[f'{score:.4f}' for score in scores]}")
        
        return cv_metrics
    
    def residual_analysis(self, y_train_pred, y_test_pred):
        """Analyze model residuals"""
        print("\n4. Residual Analysis:")
        
        # Calculate residuals
        train_residuals = self.y_train - y_train_pred
        test_residuals = self.y_test - y_test_pred
        
        # Residual statistics
        print("   Residual Statistics:")
        print(f"   Training Residuals - Mean: {train_residuals.mean():.4f}, Std: {train_residuals.std():.4f}")
        print(f"   Testing Residuals  - Mean: {test_residuals.mean():.4f}, Std: {test_residuals.std():.4f}")
        
        # Create residual plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Residuals vs Predicted Values (Training)
        axes[0, 0].scatter(y_train_pred, train_residuals, alpha=0.6, color='blue')
        axes[0, 0].axhline(y=0, color='red', linestyle='--')
        axes[0, 0].set_xlabel('Predicted Values')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title('Training: Residuals vs Predicted')
        
        # 2. Residuals vs Predicted Values (Testing)
        axes[0, 1].scatter(y_test_pred, test_residuals, alpha=0.6, color='green')
        axes[0, 1].axhline(y=0, color='red', linestyle='--')
        axes[0, 1].set_xlabel('Predicted Values')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Testing: Residuals vs Predicted')
        
        # 3. Histogram of Residuals (Training)
        axes[1, 0].hist(train_residuals, bins=30, alpha=0.7, color='blue', density=True)
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Density')
        axes[1, 0].set_title('Training: Residual Distribution')
        
        # 4. Histogram of Residuals (Testing)
        axes[1, 1].hist(test_residuals, bins=30, alpha=0.7, color='green', density=True)
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Testing: Residual Distribution')
        
        plt.tight_layout()
        plt.savefig('plots/residual_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("   ✓ Residual plots saved to plots/residual_analysis.png")
    
    def prediction_vs_actual_plots(self, y_train_pred, y_test_pred):
        """Create prediction vs actual value plots"""
        print("\n5. Prediction vs Actual Analysis:")
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Training set
        axes[0].scatter(self.y_train, y_train_pred, alpha=0.6, color='blue')
        axes[0].plot([self.y_train.min(), self.y_train.max()], 
                    [self.y_train.min(), self.y_train.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual Values')
        axes[0].set_ylabel('Predicted Values')
        axes[0].set_title(f'Training Set: Predicted vs Actual\nR² = {r2_score(self.y_train, y_train_pred):.4f}')
        
        # Testing set
        axes[1].scatter(self.y_test, y_test_pred, alpha=0.6, color='green')
        axes[1].plot([self.y_test.min(), self.y_test.max()], 
                    [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        axes[1].set_xlabel('Actual Values')
        axes[1].set_ylabel('Predicted Values')
        axes[1].set_title(f'Testing Set: Predicted vs Actual\nR² = {r2_score(self.y_test, y_test_pred):.4f}')
        
        plt.tight_layout()
        plt.savefig('plots/prediction_vs_actual.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("   ✓ Prediction vs actual plots saved to plots/prediction_vs_actual.png")
    
    def learning_curve_analysis(self):
        """Analyze learning curves"""
        print("\n6. Learning Curve Analysis:")
        
        # Combine data for learning curve
        X_full = pd.concat([self.X_train, self.X_test], axis=0)
        y_full = pd.concat([self.y_train, self.y_test], axis=0)
        
        # Generate learning curve
        train_sizes, train_scores, val_scores = learning_curve(
            self.best_model, X_full, y_full, 
            train_sizes=np.linspace(0.1, 1.0, 10),
            cv=5, scoring='r2', n_jobs=-1
        )
        
        # Calculate mean and std
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Plot learning curve
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        
        plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
        
        plt.xlabel('Training Set Size')
        plt.ylabel('R² Score')
        plt.title(f'Learning Curve: {self.best_model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('plots/learning_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("   ✓ Learning curve saved to plots/learning_curve.png")
        
        # Analyze learning curve
        final_train_score = train_mean[-1]
        final_val_score = val_mean[-1]
        gap = final_train_score - final_val_score
        
        print(f"   Final Training Score: {final_train_score:.4f}")
        print(f"   Final Validation Score: {final_val_score:.4f}")
        print(f"   Training-Validation Gap: {gap:.4f}")
        
        if gap > 0.1:
            print("   ⚠️  Model may be overfitting (large gap between training and validation)")
        elif gap < 0.02:
            print("   ✓ Model shows good generalization")
        else:
            print("   ✓ Model shows acceptable generalization")
    
    def generate_evaluation_report(self, metrics):
        """Generate comprehensive evaluation report"""
        print("\n7. Evaluation Summary:")
        
        report = {
            'model_name': self.best_model_name,
            'performance_summary': {
                'test_r2': metrics['Test_R2'],
                'test_rmse': metrics['Test_RMSE'],
                'test_mae': metrics['Test_MAE'],
                'test_mape': metrics['Test_MAPE']
            },
            'model_quality': {},
            'recommendations': []
        }
        
        # Assess model quality
        test_r2 = metrics['Test_R2']
        if test_r2 >= 0.9:
            report['model_quality']['overall'] = 'Excellent'
        elif test_r2 >= 0.8:
            report['model_quality']['overall'] = 'Good'
        elif test_r2 >= 0.7:
            report['model_quality']['overall'] = 'Fair'
        else:
            report['model_quality']['overall'] = 'Poor'
        
        # Check for overfitting
        train_test_gap = metrics['Train_R2'] - metrics['Test_R2']
        if train_test_gap > 0.1:
            report['model_quality']['overfitting'] = 'High'
            report['recommendations'].append('Consider regularization or more data to reduce overfitting')
        elif train_test_gap > 0.05:
            report['model_quality']['overfitting'] = 'Moderate'
            report['recommendations'].append('Monitor for overfitting in production')
        else:
            report['model_quality']['overfitting'] = 'Low'
        
        # Performance recommendations
        if test_r2 < 0.8:
            report['recommendations'].append('Consider feature engineering or trying different algorithms')
        
        if not np.isnan(metrics['Test_MAPE']) and metrics['Test_MAPE'] > 20:
            report['recommendations'].append('High MAPE indicates significant prediction errors')
        
        # Display report
        print(f"   Model: {report['model_name']}")
        print(f"   Overall Quality: {report['model_quality']['overall']}")
        print(f"   Overfitting Level: {report['model_quality']['overfitting']}")
        print(f"   Test R²: {report['performance_summary']['test_r2']:.4f}")
        print(f"   Test RMSE: {report['performance_summary']['test_rmse']:.4f}")
        
        if report['recommendations']:
            print("\n   Recommendations:")
            for i, rec in enumerate(report['recommendations'], 1):
                print(f"     {i}. {rec}")
        
        # Save report
        import json
        with open('models/evaluation_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        print("\n   ✓ Evaluation report saved to models/evaluation_report.json")
        
        return report

if __name__ == "__main__":
    evaluator = ModelEvaluator()
    
    if evaluator.load_data_and_model():
        metrics, y_train_pred, y_test_pred = evaluator.detailed_metrics_analysis()
        evaluator.cross_validation_analysis()
        evaluator.residual_analysis(y_train_pred, y_test_pred)
        evaluator.prediction_vs_actual_plots(y_train_pred, y_test_pred)
        evaluator.learning_curve_analysis()
        evaluator.generate_evaluation_report(metrics)