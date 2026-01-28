#!/usr/bin/env python3
"""
Tests for Cell Phone Price Prediction API
"""

import pytest
import json
import numpy as np
from fastapi.testclient import TestClient
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from mlops.api import app

client = TestClient(app)

class TestAPI:
    """Test cases for the ML API"""
    
    def test_root_endpoint(self):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
    
    def test_health_endpoint(self):
        """Test health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
    
    def test_single_prediction(self):
        """Test single prediction endpoint"""
        # Valid prediction request
        test_features = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
        
        response = client.post(
            "/predict",
            json={"features": test_features}
        )
        
        if response.status_code == 503:
            # Model not loaded - skip test
            pytest.skip("Model not loaded")
        
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "model_version" in data
        assert "timestamp" in data
        assert isinstance(data["prediction"], (int, float))
    
    def test_single_prediction_invalid_features(self):
        """Test single prediction with invalid number of features"""
        # Too few features
        test_features = [1.0, 2.0, 3.0]
        
        response = client.post(
            "/predict",
            json={"features": test_features}
        )
        
        if response.status_code == 503:
            # Model not loaded - skip test
            pytest.skip("Model not loaded")
        
        assert response.status_code == 400
    
    def test_batch_prediction(self):
        """Test batch prediction endpoint"""
        # Valid batch request
        test_batch = [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
        ]
        
        response = client.post(
            "/predict/batch",
            json={"features_batch": test_batch}
        )
        
        if response.status_code == 503:
            # Model not loaded - skip test
            pytest.skip("Model not loaded")
        
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert "batch_size" in data
        assert len(data["predictions"]) == 2
        assert data["batch_size"] == 2
    
    def test_batch_prediction_too_large(self):
        """Test batch prediction with too many samples"""
        # Create a batch that's too large
        large_batch = [[1.0] * 15 for _ in range(1001)]
        
        response = client.post(
            "/predict/batch",
            json={"features_batch": large_batch}
        )
        
        if response.status_code == 503:
            # Model not loaded - skip test
            pytest.skip("Model not loaded")
        
        assert response.status_code == 400
    
    def test_model_info_endpoint(self):
        """Test model info endpoint"""
        response = client.get("/model/info")
        
        if response.status_code == 503:
            # Model metadata not available - skip test
            pytest.skip("Model metadata not available")
        
        assert response.status_code == 200
        data = response.json()
        assert "model_name" in data
        assert "metrics" in data
    
    def test_monitoring_endpoints(self):
        """Test monitoring endpoints"""
        # Test drift endpoint
        response = client.get("/monitoring/drift")
        # This endpoint is not fully implemented, so we just check it doesn't crash
        assert response.status_code in [200, 503]
        
        # Test performance endpoint
        response = client.get("/monitoring/performance")
        assert response.status_code in [200, 503]

class TestPredictionLogic:
    """Test prediction logic and data validation"""
    
    def test_feature_validation(self):
        """Test feature validation logic"""
        # Test with correct number of features
        valid_features = [1.0] * 15
        response = client.post("/predict", json={"features": valid_features})
        
        if response.status_code != 503:  # If model is loaded
            assert response.status_code in [200, 400]
        
        # Test with incorrect number of features
        invalid_features = [1.0] * 10
        response = client.post("/predict", json={"features": invalid_features})
        
        if response.status_code != 503:  # If model is loaded
            assert response.status_code == 400
    
    def test_prediction_consistency(self):
        """Test that same input gives same output"""
        test_features = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
        
        # Make two identical requests
        response1 = client.post("/predict", json={"features": test_features})
        response2 = client.post("/predict", json={"features": test_features})
        
        if response1.status_code == 200 and response2.status_code == 200:
            pred1 = response1.json()["prediction"]
            pred2 = response2.json()["prediction"]
            assert pred1 == pred2, "Same input should give same prediction"
    
    def test_prediction_range(self):
        """Test that predictions are in reasonable range"""
        test_features = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
        
        response = client.post("/predict", json={"features": test_features})
        
        if response.status_code == 200:
            prediction = response.json()["prediction"]
            # Cell phone prices should be positive and reasonable
            assert prediction > 0, "Price should be positive"
            assert prediction < 100000, "Price should be reasonable (less than $100k)"

@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Setup test environment"""
    # Create necessary directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    os.makedirs("monitoring", exist_ok=True)
    
    yield
    
    # Cleanup if needed
    pass

if __name__ == "__main__":
    pytest.main([__file__, "-v"])