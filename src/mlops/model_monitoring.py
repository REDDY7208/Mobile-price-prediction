#!/usr/bin/env python3
"""
Model Monitoring and Drift Detection for Cell Phone Price Prediction
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

class DataDriftDetector:
    def __init__(self, reference_data, threshold=0.1):
        """
        Initialize drift detector with reference data
        
        Args:
            reference_data: Training data used as reference
            threshold: Threshold for drift detection (0.1 = 10% change)
        """
        self.reference_data = reference_data
        self.threshold = threshold
        self.reference_stats = self._calculate_stats(reference_data)
    
    def _calculate_stats(self, data):
        """Calculate statistical properties of data"""
        stats_dict = {}
        
        for column in data.columns:
            if data[column].dtype in ['int64', 'float64']:
                stats_dict[column] = {
                    'mean': float(data[column].mean()),
                    'std': float(data[column].std()),
                    'min': float(data[column].min()),
                    'max': float(data[column].max()),
                    'median': float(data[column].median()),
                    'q25': float(data[column].quantile(0.25)),
                    'q75': float(data[column].quantile(0.75))
                }
            else:
                # Categorical data
                value_counts = data[column].value_counts(normalize=True)
                stats_dict[column] = {
                    'value_counts': {str(k): float(v) for k, v in value_counts.to_dict().items()},
                    'unique_count': int(data[column].nunique()),
                    'most_frequent': str(value_counts.index[0]) if len(value_counts) > 0 else None
                }
        
        return stats_dict
    
    def detect_drift(self, new_data):
        """Detect drift in new data compared to reference"""
        new_stats = self._calculate_stats(new_data)
        drift_results = {}
        
        for column in self.reference_stats.keys():
            if column not in new_data.columns:
                drift_results[column] = {
                    'drift_detected': True,
                    'reason': 'Column missing in new data',
                    'severity': 'high'
                }
                continue
            
            if new_data[column].dtype in ['int64', 'float64']:
                drift_info = self._detect_numerical_drift(column, new_stats[column])
            else:
                drift_info = self._detect_categorical_drift(column, new_stats[column])
            
            drift_results[column] = drift_info
        
        return drift_results
    
    def _detect_numerical_drift(self, column, new_stats):
        """Detect drift in numerical features"""
        ref_stats = self.reference_stats[column]
        
        # Calculate relative changes and convert to Python native types
        mean_change = float(abs(new_stats['mean'] - ref_stats['mean']) / abs(ref_stats['mean']) if ref_stats['mean'] != 0 else 0)
        std_change = float(abs(new_stats['std'] - ref_stats['std']) / abs(ref_stats['std']) if ref_stats['std'] != 0 else 0)
        
        # Check for drift
        drift_detected = mean_change > self.threshold or std_change > self.threshold
        
        severity = 'low'
        if mean_change > self.threshold * 2 or std_change > self.threshold * 2:
            severity = 'high'
        elif mean_change > self.threshold or std_change > self.threshold:
            severity = 'medium'
        
        return {
            'drift_detected': drift_detected,
            'mean_change': mean_change,
            'std_change': std_change,
            'severity': severity,
            'details': {
                'ref_mean': float(ref_stats['mean']),
                'new_mean': float(new_stats['mean']),
                'ref_std': float(ref_stats['std']),
                'new_std': float(new_stats['std'])
            }
        }
    
    def _detect_categorical_drift(self, column, new_stats):
        """Detect drift in categorical features"""
        ref_stats = self.reference_stats[column]
        
        # Compare value distributions
        ref_counts = ref_stats['value_counts']
        new_counts = new_stats['value_counts']
        
        # Calculate distribution difference
        all_values = set(ref_counts.keys()) | set(new_counts.keys())
        distribution_diff = 0
        
        for value in all_values:
            ref_prob = ref_counts.get(value, 0)
            new_prob = new_counts.get(value, 0)
            distribution_diff += abs(ref_prob - new_prob)
        
        distribution_diff = float(distribution_diff)
        drift_detected = distribution_diff > self.threshold
        
        severity = 'low'
        if distribution_diff > self.threshold * 2:
            severity = 'high'
        elif distribution_diff > self.threshold:
            severity = 'medium'
        
        return {
            'drift_detected': drift_detected,
            'distribution_diff': distribution_diff,
            'severity': severity,
            'details': {
                'ref_unique_count': int(ref_stats['unique_count']),
                'new_unique_count': int(new_stats['unique_count']),
                'ref_most_frequent': str(ref_stats['most_frequent']) if ref_stats['most_frequent'] else None,
                'new_most_frequent': str(new_stats['most_frequent']) if new_stats['most_frequent'] else None
            }
        }

class ModelPerformanceMonitor:
    def __init__(self, model, model_name, monitoring_dir="monitoring/"):
        self.model = model
        self.model_name = model_name
        self.monitoring_dir = monitoring_dir
        os.makedirs(monitoring_dir, exist_ok=True)
        
        self.performance_log = os.path.join(monitoring_dir, f"{model_name}_performance.json")
        self.drift_log = os.path.join(monitoring_dir, f"{model_name}_drift.json")
    
    def log_performance(self, X, y_true, y_pred, timestamp=None):
        """Log model performance metrics"""
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        
        # Calculate metrics and convert to Python native types for JSON serialization
        metrics = {
            'timestamp': timestamp,
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'mse': float(mean_squared_error(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'r2': float(r2_score(y_true, y_pred)),
            'mape': float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
            'sample_size': int(len(y_true)),
            'prediction_mean': float(np.mean(y_pred)),
            'prediction_std': float(np.std(y_pred)),
            'actual_mean': float(np.mean(y_true)),
            'actual_std': float(np.std(y_true))
        }
        
        # Load existing log
        if os.path.exists(self.performance_log):
            with open(self.performance_log, 'r') as f:
                performance_history = json.load(f)
        else:
            performance_history = []
        
        # Append new metrics
        performance_history.append(metrics)
        
        # Save updated log
        with open(self.performance_log, 'w') as f:
            json.dump(performance_history, f, indent=2)
        
        print(f"📊 Performance logged for {self.model_name}")
        print(f"   R²: {metrics['r2']:.4f}")
        print(f"   RMSE: {metrics['rmse']:.2f}")
        print(f"   Sample size: {metrics['sample_size']}")
        
        return metrics
    
    def log_drift(self, drift_results, timestamp=None):
        """Log drift detection results"""
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        
        drift_summary = {
            'timestamp': timestamp,
            'total_features': len(drift_results),
            'features_with_drift': sum(1 for r in drift_results.values() if r['drift_detected']),
            'high_severity_drift': sum(1 for r in drift_results.values() if r.get('severity') == 'high'),
            'medium_severity_drift': sum(1 for r in drift_results.values() if r.get('severity') == 'medium'),
            'drift_details': drift_results
        }
        
        # Load existing log
        if os.path.exists(self.drift_log):
            with open(self.drift_log, 'r') as f:
                drift_history = json.load(f)
        else:
            drift_history = []
        
        # Append new drift results
        drift_history.append(drift_summary)
        
        # Save updated log
        with open(self.drift_log, 'w') as f:
            json.dump(drift_history, f, indent=2)
        
        print(f"🔍 Drift logged for {self.model_name}")
        print(f"   Features with drift: {drift_summary['features_with_drift']}/{drift_summary['total_features']}")
        print(f"   High severity: {drift_summary['high_severity_drift']}")
        
        return drift_summary
    
    def get_performance_trend(self, days=30):
        """Get performance trend over last N days"""
        if not os.path.exists(self.performance_log):
            return None
        
        with open(self.performance_log, 'r') as f:
            performance_history = json.load(f)
        
        # Filter by date
        cutoff_date = datetime.now() - timedelta(days=days)
        recent_performance = [
            p for p in performance_history 
            if datetime.fromisoformat(p['timestamp']) >= cutoff_date
        ]
        
        if not recent_performance:
            return None
        
        # Calculate trends and convert to Python native types
        r2_values = [p['r2'] for p in recent_performance]
        rmse_values = [p['rmse'] for p in recent_performance]
        
        trend_analysis = {
            'period_days': days,
            'data_points': len(recent_performance),
            'r2_trend': {
                'current': float(r2_values[-1]) if r2_values else None,
                'mean': float(np.mean(r2_values)),
                'std': float(np.std(r2_values)),
                'min': float(np.min(r2_values)),
                'max': float(np.max(r2_values))
            },
            'rmse_trend': {
                'current': float(rmse_values[-1]) if rmse_values else None,
                'mean': float(np.mean(rmse_values)),
                'std': float(np.std(rmse_values)),
                'min': float(np.min(rmse_values)),
                'max': float(np.max(rmse_values))
            }
        }
        
        return trend_analysis
    
    def generate_monitoring_report(self):
        """Generate comprehensive monitoring report"""
        report = {
            'model_name': self.model_name,
            'report_timestamp': datetime.now().isoformat(),
            'performance_trend': self.get_performance_trend(30),
            'alerts': []
        }
        
        # Check for performance degradation
        trend = report['performance_trend']
        if trend and trend['data_points'] > 1:
            current_r2 = trend['r2_trend']['current']
            mean_r2 = trend['r2_trend']['mean']
            
            if current_r2 < mean_r2 - 2 * trend['r2_trend']['std']:
                report['alerts'].append({
                    'type': 'performance_degradation',
                    'severity': 'high',
                    'message': f"R² dropped significantly: {current_r2:.4f} vs mean {mean_r2:.4f}"
                })
        
        # Check recent drift
        if os.path.exists(self.drift_log):
            with open(self.drift_log, 'r') as f:
                drift_history = json.load(f)
            
            if drift_history:
                latest_drift = drift_history[-1]
                if latest_drift['high_severity_drift'] > 0:
                    report['alerts'].append({
                        'type': 'data_drift',
                        'severity': 'high',
                        'message': f"High severity drift detected in {latest_drift['high_severity_drift']} features"
                    })
        
        # Save report
        report_path = os.path.join(self.monitoring_dir, f"{self.model_name}_monitoring_report.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"📋 Monitoring report generated: {report_path}")
        print(f"   Alerts: {len(report['alerts'])}")
        
        return report