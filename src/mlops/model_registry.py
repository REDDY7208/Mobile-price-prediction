#!/usr/bin/env python3
"""
Model Registry for Cell Phone Price Prediction
"""

import os
import json
import pickle
import joblib
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import mlflow
import mlflow.pyfunc

class ModelRegistry:
    def __init__(self, registry_path="models/registry/"):
        self.registry_path = registry_path
        os.makedirs(registry_path, exist_ok=True)
        self.metadata_file = os.path.join(registry_path, "registry_metadata.json")
        
        # Initialize metadata if doesn't exist
        if not os.path.exists(self.metadata_file):
            self._initialize_metadata()
    
    def _initialize_metadata(self):
        """Initialize registry metadata"""
        metadata = {
            "models": {},
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat()
        }
        
        with open(self.metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _load_metadata(self):
        """Load registry metadata"""
        with open(self.metadata_file, 'r') as f:
            return json.load(f)
    
    def _save_metadata(self, metadata):
        """Save registry metadata"""
        metadata["last_updated"] = datetime.now().isoformat()
        with open(self.metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def register_model(self, model, model_name, version, metrics, 
                      hyperparams=None, description=None, stage="staging"):
        """Register a new model version"""
        
        metadata = self._load_metadata()
        
        # Create model entry if doesn't exist
        if model_name not in metadata["models"]:
            metadata["models"][model_name] = {
                "versions": {},
                "latest_version": version,
                "production_version": None,
                "created_at": datetime.now().isoformat()
            }
        
        # Save model file
        model_filename = f"{model_name}_v{version}.pkl"
        model_path = os.path.join(self.registry_path, model_filename)
        
        try:
            joblib.dump(model, model_path)
        except:
            # Fallback to pickle
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        
        # Update metadata
        version_info = {
            "version": version,
            "model_path": model_path,
            "metrics": {k: float(v) if isinstance(v, (np.floating, np.integer)) else v for k, v in metrics.items()},
            "hyperparams": hyperparams or {},
            "description": description or f"{model_name} version {version}",
            "stage": stage,
            "created_at": datetime.now().isoformat(),
            "model_size_mb": float(os.path.getsize(model_path) / (1024**2))
        }
        
        metadata["models"][model_name]["versions"][version] = version_info
        metadata["models"][model_name]["latest_version"] = version
        
        self._save_metadata(metadata)
        
        print(f"✅ Model registered: {model_name} v{version}")
        print(f"   Stage: {stage}")
        print(f"   Test R²: {metrics.get('test_r2', 'N/A')}")
        print(f"   Model size: {version_info['model_size_mb']:.2f} MB")
        
        return version_info
    
    def load_model(self, model_name, version=None, stage=None):
        """Load a model from registry"""
        metadata = self._load_metadata()
        
        if model_name not in metadata["models"]:
            raise ValueError(f"Model {model_name} not found in registry")
        
        model_info = metadata["models"][model_name]
        
        # Determine which version to load
        if version:
            if version not in model_info["versions"]:
                raise ValueError(f"Version {version} not found for model {model_name}")
            version_to_load = version
        elif stage == "production":
            version_to_load = model_info.get("production_version")
            if not version_to_load:
                raise ValueError(f"No production version set for model {model_name}")
        else:
            version_to_load = model_info["latest_version"]
        
        # Load model
        version_info = model_info["versions"][version_to_load]
        model_path = version_info["model_path"]
        
        try:
            model = joblib.load(model_path)
        except:
            # Fallback to pickle
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
        
        print(f"✅ Loaded model: {model_name} v{version_to_load}")
        print(f"   Stage: {version_info['stage']}")
        
        return model, version_info
    
    def promote_to_production(self, model_name, version):
        """Promote a model version to production"""
        metadata = self._load_metadata()
        
        if model_name not in metadata["models"]:
            raise ValueError(f"Model {model_name} not found in registry")
        
        if version not in metadata["models"][model_name]["versions"]:
            raise ValueError(f"Version {version} not found for model {model_name}")
        
        # Update stages
        old_production = metadata["models"][model_name].get("production_version")
        if old_production:
            metadata["models"][model_name]["versions"][old_production]["stage"] = "archived"
        
        metadata["models"][model_name]["versions"][version]["stage"] = "production"
        metadata["models"][model_name]["production_version"] = version
        
        self._save_metadata(metadata)
        
        print(f"✅ Promoted {model_name} v{version} to production")
        if old_production:
            print(f"   Previous production v{old_production} archived")
    
    def list_models(self):
        """List all models in registry"""
        metadata = self._load_metadata()
        
        if not metadata["models"]:
            print("No models in registry")
            return
        
        print("📋 Model Registry:")
        print("=" * 60)
        
        for model_name, model_info in metadata["models"].items():
            print(f"\n🤖 {model_name}")
            print(f"   Latest: v{model_info['latest_version']}")
            print(f"   Production: v{model_info.get('production_version', 'None')}")
            print(f"   Versions: {len(model_info['versions'])}")
            
            # Show version details
            for version, version_info in model_info["versions"].items():
                stage_emoji = "🚀" if version_info["stage"] == "production" else "🔧"
                test_r2 = version_info["metrics"].get("test_r2", "N/A")
                print(f"     {stage_emoji} v{version} ({version_info['stage']}) - R²: {test_r2}")
    
    def compare_models(self, model_name, version1, version2):
        """Compare two model versions"""
        metadata = self._load_metadata()
        
        if model_name not in metadata["models"]:
            raise ValueError(f"Model {model_name} not found in registry")
        
        versions = metadata["models"][model_name]["versions"]
        
        if version1 not in versions or version2 not in versions:
            raise ValueError("One or both versions not found")
        
        v1_info = versions[version1]
        v2_info = versions[version2]
        
        print(f"📊 Comparing {model_name} v{version1} vs v{version2}")
        print("=" * 50)
        
        metrics_to_compare = ["test_r2", "test_rmse", "test_mae", "test_mape"]
        
        for metric in metrics_to_compare:
            v1_val = v1_info["metrics"].get(metric, "N/A")
            v2_val = v2_info["metrics"].get(metric, "N/A")
            
            if v1_val != "N/A" and v2_val != "N/A":
                diff = v2_val - v1_val
                better = "📈" if (metric == "test_r2" and diff > 0) or (metric != "test_r2" and diff < 0) else "📉"
                print(f"{metric:12}: v{version1}={v1_val:.4f} | v{version2}={v2_val:.4f} | Diff={diff:+.4f} {better}")
            else:
                print(f"{metric:12}: v{version1}={v1_val} | v{version2}={v2_val}")
    
    def cleanup_old_versions(self, model_name, keep_versions=3):
        """Clean up old model versions (keep latest N versions)"""
        metadata = self._load_metadata()
        
        if model_name not in metadata["models"]:
            raise ValueError(f"Model {model_name} not found in registry")
        
        model_info = metadata["models"][model_name]
        versions = list(model_info["versions"].keys())
        
        if len(versions) <= keep_versions:
            print(f"Only {len(versions)} versions exist, nothing to cleanup")
            return
        
        # Sort versions and keep latest N
        versions.sort(key=lambda x: model_info["versions"][x]["created_at"], reverse=True)
        versions_to_delete = versions[keep_versions:]
        
        # Don't delete production version
        production_version = model_info.get("production_version")
        if production_version in versions_to_delete:
            versions_to_delete.remove(production_version)
        
        # Delete old versions
        for version in versions_to_delete:
            version_info = model_info["versions"][version]
            model_path = version_info["model_path"]
            
            if os.path.exists(model_path):
                os.remove(model_path)
            
            del model_info["versions"][version]
            print(f"🗑️  Deleted {model_name} v{version}")
        
        self._save_metadata(metadata)
        print(f"✅ Cleanup completed, kept {len(model_info['versions'])} versions")