#!/usr/bin/env python3
"""
FastAPI Model Serving for Cell Phone Price Prediction
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import pickle
import joblib
import json
import os
from datetime import datetime
from typing import List, Dict, Any, Optional
import logging
from contextlib import asynccontextmanager

# Import monitoring components
from model_monitoring import ModelPerformanceMonitor, DataDriftDetector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model and monitoring
model = None
model_metadata = None
drift_detector = None
performance_monitor = None
reference_data = None

class PredictionRequest(BaseModel):
    features: List[float] = Field(..., description="List of feature values for prediction")
    
    class Config:
        schema_extra = {
            "example": {
                "features": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
            }
        }

class PredictionResponse(BaseModel):
    prediction: float = Field(..., description="Predicted cell phone price")
    model_version: str = Field(..., description="Version of the model used")
    timestamp: str = Field(..., description="Prediction timestamp")
    confidence_interval: Optional[Dict[str, float]] = Field(None, description="Prediction confidence interval")

class BatchPredictionRequest(BaseModel):
    features_batch: List[List[float]] = Field(..., description="Batch of feature vectors")
    
class BatchPredictionResponse(BaseModel):
    predictions: List[float] = Field(..., description="List of predictions")
    model_version: str = Field(..., description="Version of the model used")
    timestamp: str = Field(..., description="Prediction timestamp")
    batch_size: int = Field(..., description="Number of predictions made")

class HealthResponse(BaseModel):
    status: str = Field(..., description="API health status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_version: str = Field(None, description="Loaded model version")
    uptime: str = Field(..., description="API uptime")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("🚀 Starting Cell Phone Price Prediction API")
    load_model_and_setup_monitoring()
    yield
    # Shutdown
    logger.info("🛑 Shutting down API")

# Initialize FastAPI app
app = FastAPI(
    title="Cell Phone Price Prediction API",
    description="ML API for predicting cell phone prices using trained models",
    version="1.0.0",
    lifespan=lifespan
)

def load_model_and_setup_monitoring():
    """Load model and setup monitoring components"""
    global model, model_metadata, drift_detector, performance_monitor, reference_data
    
    try:
        # Load best model
        model_path = "models/best_model.pkl"
        if not os.path.exists(model_path):
            model_path = "models/optimized_best_model.pkl"
        
        if os.path.exists(model_path):
            try:
                model = joblib.load(model_path)
            except:
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
            
            logger.info(f"✅ Model loaded from {model_path}")
        else:
            logger.error("❌ No model file found")
            return
        
        # Load model metadata
        metadata_path = "models/model_metadata.json"
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                model_metadata = json.load(f)
            logger.info("✅ Model metadata loaded")
        
        # Load reference data for drift detection
        reference_path = "data/X_train.csv"
        if os.path.exists(reference_path):
            reference_data = pd.read_csv(reference_path)
            drift_detector = DataDriftDetector(reference_data)
            logger.info("✅ Drift detector initialized")
        
        # Initialize performance monitor
        performance_monitor = ModelPerformanceMonitor(
            model, 
            model_metadata.get('best_model_name', 'unknown') if model_metadata else 'unknown'
        )
        logger.info("✅ Performance monitor initialized")
        
    except Exception as e:
        logger.error(f"❌ Failed to load model: {str(e)}")

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Cell Phone Price Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    global model, model_metadata
    
    model_version = "unknown"
    if model_metadata:
        model_version = f"{model_metadata.get('best_model_name', 'unknown')}_v1.0"
    
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        model_version=model_version,
        uptime="running"
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, background_tasks: BackgroundTasks):
    """Make a single prediction"""
    global model, model_metadata, performance_monitor
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Validate input features
        if len(request.features) != 15:  # Assuming 15 features based on your pipeline
            raise HTTPException(
                status_code=400, 
                detail=f"Expected 15 features, got {len(request.features)}"
            )
        
        # Convert to numpy array and reshape
        features = np.array(request.features).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Get model version
        model_version = "unknown"
        if model_metadata:
            model_version = f"{model_metadata.get('best_model_name', 'unknown')}_v1.0"
        
        # Calculate confidence interval (simple approach using model uncertainty)
        confidence_interval = None
        try:
            # For ensemble models, we can estimate uncertainty
            if hasattr(model, 'estimators_'):
                predictions = [estimator.predict(features)[0] for estimator in model.estimators_]
                std = np.std(predictions)
                confidence_interval = {
                    "lower": float(prediction - 1.96 * std),
                    "upper": float(prediction + 1.96 * std)
                }
        except:
            pass
        
        # Log prediction for monitoring (in background)
        background_tasks.add_task(log_prediction, features, prediction)
        
        return PredictionResponse(
            prediction=float(prediction),
            model_version=model_version,
            timestamp=datetime.now().isoformat(),
            confidence_interval=confidence_interval
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest, background_tasks: BackgroundTasks):
    """Make batch predictions"""
    global model, model_metadata
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Validate batch size
        if len(request.features_batch) > 1000:
            raise HTTPException(status_code=400, detail="Batch size too large (max 1000)")
        
        # Validate features
        for i, features in enumerate(request.features_batch):
            if len(features) != 15:
                raise HTTPException(
                    status_code=400,
                    detail=f"Row {i}: Expected 15 features, got {len(features)}"
                )
        
        # Convert to numpy array
        features_array = np.array(request.features_batch)
        
        # Make predictions
        predictions = model.predict(features_array)
        
        # Get model version
        model_version = "unknown"
        if model_metadata:
            model_version = f"{model_metadata.get('best_model_name', 'unknown')}_v1.0"
        
        # Log batch prediction for monitoring (in background)
        background_tasks.add_task(log_batch_prediction, features_array, predictions)
        
        return BatchPredictionResponse(
            predictions=[float(p) for p in predictions],
            model_version=model_version,
            timestamp=datetime.now().isoformat(),
            batch_size=len(predictions)
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/model/info")
async def model_info():
    """Get model information"""
    global model_metadata
    
    if model_metadata is None:
        raise HTTPException(status_code=503, detail="Model metadata not available")
    
    return {
        "model_name": model_metadata.get('best_model_name', 'unknown'),
        "training_timestamp": model_metadata.get('training_timestamp', 'unknown'),
        "metrics": model_metadata.get('best_model_metrics', {}),
        "available_models": model_metadata.get('all_models', [])
    }

@app.get("/monitoring/drift")
async def check_drift():
    """Check for data drift in recent predictions"""
    global drift_detector
    
    if drift_detector is None:
        raise HTTPException(status_code=503, detail="Drift detector not available")
    
    # This is a simplified example - in production, you'd check recent prediction data
    return {
        "message": "Drift detection endpoint - implement with recent prediction data",
        "status": "not_implemented"
    }

@app.get("/monitoring/performance")
async def get_performance():
    """Get model performance metrics"""
    global performance_monitor
    
    if performance_monitor is None:
        raise HTTPException(status_code=503, detail="Performance monitor not available")
    
    try:
        trend = performance_monitor.get_performance_trend(days=7)
        return {
            "performance_trend": trend,
            "status": "available" if trend else "no_data"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get performance data: {str(e)}")

async def log_prediction(features, prediction):
    """Log single prediction for monitoring"""
    try:
        # In a real system, you'd store this in a database
        # For now, we'll just log it
        logger.info(f"Prediction logged: {prediction:.2f}")
    except Exception as e:
        logger.error(f"Failed to log prediction: {str(e)}")

async def log_batch_prediction(features_array, predictions):
    """Log batch predictions for monitoring"""
    try:
        # In a real system, you'd store this in a database
        logger.info(f"Batch prediction logged: {len(predictions)} predictions")
    except Exception as e:
        logger.error(f"Failed to log batch prediction: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    
    # Load model on startup
    load_model_and_setup_monitoring()
    
    # Run the API
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )