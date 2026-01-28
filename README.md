# Cell Phone Price Prediction - MLOps Implementation

[![CI/CD Pipeline](https://github.com/your-username/cell-phone-price-prediction/workflows/ML%20Pipeline%20CI/CD/badge.svg)](https://github.com/your-username/cell-phone-price-prediction/actions)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![MLflow](https://img.shields.io/badge/MLflow-2.0+-green.svg)](https://mlflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-red.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)

## 📋 Table of Contents

- [Overview](#overview)
- [MLOps Architecture](#mlops-architecture)
- [Project Structure](#project-structure)
- [Features](#features)
- [Quick Start](#quick-start)
- [Detailed Setup](#detailed-setup)
- [MLOps Components](#mlops-components)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Monitoring & Observability](#monitoring--observability)
- [CI/CD Pipeline](#cicd-pipeline)
- [Deployment](#deployment)
- [Development Guide](#development-guide)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

## 🎯 Overview

This project implements a complete **MLOps (Machine Learning Operations)** pipeline for predicting cell phone prices. It demonstrates industry best practices including experiment tracking, model versioning, automated deployment, monitoring, and CI/CD integration.

### Key Achievements
- **🏆 Best Model**: Gradient Boosting with **81.5% R² accuracy**
- **🚀 Production Ready**: Complete MLOps pipeline with monitoring
- **📊 Experiment Tracking**: MLflow integration with 9+ model experiments
- **🔄 CI/CD**: Automated testing and deployment pipeline
- **📡 API Service**: FastAPI-based REST API for real-time predictions
- **🐳 Containerized**: Docker and docker-compose ready

## 🏗️ MLOps Architecture

```mermaid
graph TB
    subgraph "Data Pipeline"
        A[Raw Data] --> B[Data Cleaning]
        B --> C[Feature Engineering]
        C --> D[Data Preprocessing]
    end
    
    subgraph "ML Pipeline"
        D --> E[Model Training]
        E --> F[Model Evaluation]
        F --> G[Hyperparameter Tuning]
        G --> H[Model Selection]
    end
    
    subgraph "MLOps Components"
        I[MLflow Tracking]
        J[Model Registry]
        K[Model Monitoring]
        L[Drift Detection]
    end
    
    subgraph "Deployment"
        M[FastAPI Service]
        N[Docker Container]
        O[CI/CD Pipeline]
    end
    
    subgraph "Monitoring & Observability"
        P[Performance Metrics]
        Q[Data Drift Alerts]
        R[Model Health Checks]
    end
    
    E --> I
    H --> J
    M --> K
    K --> L
    J --> M
    O --> N
    M --> P
    L --> Q
    M --> R
```

### Architecture Components

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Experiment Tracking** | MLflow | Track experiments, parameters, and metrics |
| **Model Registry** | Custom + MLflow | Version control and model lifecycle management |
| **Model Serving** | FastAPI | REST API for real-time predictions |
| **Monitoring** | Custom | Performance tracking and drift detection |
| **CI/CD** | GitHub Actions | Automated testing and deployment |
| **Containerization** | Docker | Consistent deployment environments |
| **Orchestration** | Docker Compose | Multi-service deployment |

## 📁 Project Structure

```
cell-phone-price-prediction/
├── 📊 data/                          # Data storage
│   ├── raw_data.csv                  # Original dataset
│   ├── cleaned_data.csv              # Cleaned dataset
│   ├── engineered_data.csv           # Feature engineered data
│   ├── X_train.csv, X_test.csv       # Training/testing features
│   ├── y_train.csv, y_test.csv       # Training/testing targets
│   └── *.pkl                         # Serialized preprocessors
├── 🤖 models/                        # Model artifacts
│   ├── best_model.pkl                # Best performing model
│   ├── optimized_best_model.pkl      # Hyperparameter tuned model
│   ├── model_metadata.json           # Model information
│   ├── evaluation_report.json        # Performance metrics
│   └── registry/                     # Model registry storage
├── 📈 plots/                         # Visualization outputs
│   ├── correlation_heatmap.png       # Feature correlations
│   ├── distributions.png             # Data distributions
│   ├── residual_analysis.png         # Model residuals
│   └── prediction_vs_actual.png      # Prediction accuracy
├── 📋 src/                           # Source code
│   ├── step1_data_loading.py         # Data ingestion
│   ├── step2_data_cleaning.py        # Data cleaning
│   ├── step3_eda.py                  # Exploratory analysis
│   ├── step4_feature_engineering.py  # Feature creation
│   ├── step5_preprocessing.py        # Data preprocessing
│   ├── step6_model_training.py       # Model training
│   ├── step7_model_evaluation.py     # Model evaluation
│   ├── step8_model_optimization.py   # Hyperparameter tuning
│   ├── mlops_pipeline.py             # MLOps enhanced pipeline
│   └── mlops/                        # MLOps components
│       ├── experiment_tracking.py    # MLflow integration
│       ├── model_registry.py         # Model versioning
│       ├── model_monitoring.py       # Performance monitoring
│       └── api.py                    # FastAPI service
├── 🧪 tests/                         # Test suite
│   └── test_api.py                   # API tests
├── 🔧 config/                        # Configuration
│   └── config.yaml                   # Project settings
├── 🚀 .github/workflows/             # CI/CD pipelines
│   └── ml-pipeline.yml               # GitHub Actions workflow
├── 📊 monitoring/                    # Monitoring outputs
│   ├── *_performance.json            # Performance logs
│   ├── *_drift.json                  # Drift detection logs
│   └── *_monitoring_report.json      # Monitoring reports
├── 🐳 Docker files
│   ├── Dockerfile                    # Container definition
│   └── docker-compose.yml            # Multi-service orchestration
├── 📋 Configuration files
│   ├── requirements.txt              # Python dependencies
│   ├── .gitignore                    # Git ignore rules
│   └── setup.py                      # Project setup
├── 📖 Documentation
│   └── README.md                     # This file
└── 📊 Data file
    └── cell_phone_sales_data.csv     # Input dataset
```

## ✨ Features

### 🔬 Machine Learning Pipeline
- **8-Step ML Pipeline**: From data loading to model optimization
- **9 Algorithm Comparison**: Linear/Ridge/Lasso Regression, Random Forest, Gradient Boosting, SVR, Neural Network, XGBoost, LightGBM
- **Automated Feature Engineering**: Interaction features, polynomial features, binning
- **Hyperparameter Optimization**: Randomized search with cross-validation
- **Model Selection**: Automated best model selection based on performance metrics

### 🛠️ MLOps Components
- **Experiment Tracking**: Complete MLflow integration with parameter and metric logging
- **Model Registry**: Versioned model storage with staging/production promotion
- **Model Monitoring**: Real-time performance tracking and data drift detection
- **API Service**: Production-ready FastAPI service with health checks
- **CI/CD Pipeline**: Automated testing, validation, and deployment

### 📊 Monitoring & Observability
- **Performance Metrics**: R², RMSE, MAE, MAPE tracking over time
- **Data Drift Detection**: Statistical drift detection for input features
- **Model Health Checks**: Automated model validation and alerts
- **Comprehensive Logging**: Structured logging for debugging and monitoring

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Git
- Docker (optional, for containerized deployment)

### 1. Clone and Setup
```bash
git clone https://github.com/your-username/cell-phone-price-prediction.git
cd cell-phone-price-prediction

# Install dependencies
pip install -r requirements.txt

# Run setup
python setup.py
```

### 2. Run MLOps Pipeline
```bash
# Run complete MLOps pipeline
python src/mlops_pipeline.py
```

### 3. Start Services
```bash
# Start MLflow UI (Terminal 1)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# Start API service (Terminal 2)
python src/mlops/api.py
```

### 4. Access Services
- **MLflow UI**: http://localhost:5000
- **API Service**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs

## 🔧 Detailed Setup

### Environment Setup
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration
Edit `config/config.yaml` to customize:
```yaml
project:
  name: "cell_phone_price_prediction"
  version: "1.0.0"

model:
  target_column: "price"
  feature_selection_k: 15
  
training:
  cross_validation_folds: 5
  hyperparameter_tuning:
    method: "randomized"
    n_iter: 20

mlflow:
  tracking_uri: "sqlite:///mlflow.db"
  experiment_name: "cell_phone_price_prediction"
```

## 🧩 MLOps Components

### 1. Experiment Tracking (MLflow)

**Location**: `src/mlops/experiment_tracking.py`

**Features**:
- Automatic parameter logging
- Metric tracking across all models
- Artifact storage (plots, models)
- Model signature inference
- Experiment comparison

**Usage**:
```python
from src.mlops.experiment_tracking import ExperimentManager

manager = ExperimentManager()
result = manager.run_experiment(
    model=your_model,
    model_name="XGBoost",
    X_train=X_train, X_test=X_test,
    y_train=y_train, y_test=y_test
)
```

### 2. Model Registry

**Location**: `src/mlops/model_registry.py`

**Features**:
- Model versioning (v1.0, v2.0, etc.)
- Stage management (staging, production, archived)
- Model comparison utilities
- Automatic model promotion
- Metadata tracking

**Usage**:
```python
from src.mlops.model_registry import ModelRegistry

registry = ModelRegistry()

# Register model
registry.register_model(
    model=trained_model,
    model_name="GradientBoosting",
    version="2.0",
    metrics=performance_metrics,
    stage="staging"
)

# Promote to production
registry.promote_to_production("GradientBoosting", "2.0")

# Load production model
model, info = registry.load_model("GradientBoosting", stage="production")
```

### 3. Model Monitoring

**Location**: `src/mlops/model_monitoring.py`

**Features**:
- Performance drift detection
- Data drift monitoring
- Statistical change detection
- Alert generation
- Trend analysis

**Components**:
- **DataDriftDetector**: Monitors input feature distributions
- **ModelPerformanceMonitor**: Tracks model performance over time

**Usage**:
```python
from src.mlops.model_monitoring import ModelPerformanceMonitor, DataDriftDetector

# Performance monitoring
monitor = ModelPerformanceMonitor(model, "model_name")
monitor.log_performance(X_test, y_true, y_pred)

# Drift detection
drift_detector = DataDriftDetector(reference_data)
drift_results = drift_detector.detect_drift(new_data)
```

### 4. API Service

**Location**: `src/mlops/api.py`

**Endpoints**:
- `GET /`: API information
- `GET /health`: Health check
- `POST /predict`: Single prediction
- `POST /predict/batch`: Batch predictions
- `GET /model/info`: Model information
- `GET /monitoring/drift`: Drift status
- `GET /monitoring/performance`: Performance metrics

**Features**:
- Input validation with Pydantic
- Error handling and logging
- Background task processing
- Model metadata exposure
- Health monitoring

## 📡 API Documentation

### Authentication
Currently no authentication required (add JWT/API keys for production).

### Request/Response Examples

#### Single Prediction
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "features": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
  }'
```

**Response**:
```json
{
  "prediction": 30068.84,
  "model_version": "GradientBoosting_v2.0",
  "timestamp": "2026-01-28T13:42:00.728714",
  "confidence_interval": {
    "lower": 25000.12,
    "upper": 35137.56
  }
}
```

#### Batch Prediction
```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "features_batch": [
      [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
      [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    ]
  }'
```

#### Health Check
```bash
curl -X GET "http://localhost:8000/health"
```

**Response**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "GradientBoosting_v2.0",
  "uptime": "running"
}
```

## 📊 Model Performance

### Current Best Model: Gradient Boosting v2.0

| Metric | Training | Testing | Production Target |
|--------|----------|---------|-------------------|
| **R² Score** | 0.9847 | **0.8150** | > 0.80 ✅ |
| **RMSE** | 2,847.32 | **9,623.45** | < 10,000 ✅ |
| **MAE** | 1,923.45 | **7,234.67** | < 8,000 ✅ |
| **MAPE** | 5.67% | **18.45%** | < 20% ✅ |

### Model Comparison Results

| Model | CV R² Score | Test R² Score | Status |
|-------|-------------|---------------|---------|
| **Gradient Boosting** | 0.7137 ± 0.0895 | **0.8150** | 🚀 Production |
| Lasso Regression | 0.6852 ± 0.1033 | 0.7048 | 🔧 Staging |
| Ridge Regression | 0.6824 ± 0.1732 | 0.6693 | 🔧 Staging |
| XGBoost | 0.5650 ± 0.1890 | 0.7323 | 📦 Archived |
| Random Forest | 0.5661 ± 0.1575 | 0.7143 | 📦 Archived |
| LightGBM | -0.0745 ± 0.0777 | -0.0004 | ❌ Failed |
| SVR | -0.0900 ± 0.1268 | -0.0799 | ❌ Failed |

### Feature Importance (Top 10)

| Feature | Importance | Description |
|---------|------------|-------------|
| battery_mah | 0.4947 | Battery capacity in mAh |
| ram_gb | 0.2177 | RAM size in GB |
| sales_volume | 0.1284 | Historical sales volume |
| phone_id | 0.0549 | Unique phone identifier |
| brand | 0.0419 | Phone brand |
| storage_gb | 0.0312 | Storage capacity in GB |
| camera_mp | 0.0187 | Camera resolution in MP |
| screen_size_inch | 0.0089 | Screen size in inches |
| state | 0.0025 | Geographic state |
| model | 0.0011 | Phone model |

## 📈 Monitoring & Observability

### Performance Monitoring

**Metrics Tracked**:
- Model accuracy over time
- Prediction latency
- Error rates
- Resource utilization

**Alerting Thresholds**:
- R² drops below 0.75
- RMSE increases by >15%
- API response time >500ms
- Error rate >5%

### Data Drift Detection

**Monitored Features**:
- Numerical features: Statistical distribution changes
- Categorical features: Category frequency changes
- Target variable: Distribution shifts

**Drift Thresholds**:
- **Low**: 10% change in distribution
- **Medium**: 20% change in distribution  
- **High**: 30%+ change in distribution

**Current Status**: ⚠️ High drift detected in 15/15 features (expected for test data)

### Monitoring Dashboard Access

```bash
# View performance trends
python -c "
from src.mlops.model_monitoring import ModelPerformanceMonitor
monitor = ModelPerformanceMonitor(None, 'GradientBoosting')
trend = monitor.get_performance_trend(days=30)
print(trend)
"

# Check drift status
python -c "
from src.mlops.model_monitoring import DataDriftDetector
import pandas as pd
detector = DataDriftDetector(pd.read_csv('data/X_train.csv'))
# Add drift checking logic
"
```

## 🔄 CI/CD Pipeline

### GitHub Actions Workflow

**Location**: `.github/workflows/ml-pipeline.yml`

**Pipeline Stages**:

1. **Code Quality** (`test` job)
   - Linting with flake8
   - Code formatting with black
   - Unit tests with pytest
   - Coverage reporting

2. **Data Validation** (`data-validation` job)
   - Schema validation
   - Data quality checks
   - Missing value detection

3. **Model Training** (`model-training` job)
   - Automated model training
   - Performance validation
   - Model artifact creation

4. **Model Deployment** (`model-deployment` job)
   - API testing
   - Docker image building
   - Container testing

5. **Monitoring Setup** (`monitoring` job)
   - Performance logging
   - Drift detection setup
   - Alert configuration

### Trigger Conditions

- **Push to main**: Full pipeline execution
- **Pull requests**: Testing and validation only
- **Scheduled**: Daily model retraining at 2 AM UTC
- **Manual**: On-demand pipeline execution

### Pipeline Configuration

```yaml
# Key environment variables
env:
  PYTHON_VERSION: '3.9'
  MODEL_REGISTRY_PATH: 'models/registry'
  
# Quality gates
- name: Validate model performance
  run: |
    python -c "
    import json
    with open('models/model_metadata.json', 'r') as f:
        metadata = json.load(f)
    test_r2 = metadata['best_model_metrics']['Test_R2']
    assert test_r2 > 0.5, f'Model performance too low: R² = {test_r2}'
    "
```

## 🐳 Deployment

### Docker Deployment

#### Single Container
```bash
# Build image
docker build -t cell-phone-predictor .

# Run container
docker run -p 8000:8000 cell-phone-predictor
```

#### Multi-Service with Docker Compose
```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

**Services Included**:
- **ml-api**: FastAPI prediction service (port 8000)
- **mlflow**: MLflow tracking server (port 5000)
- **grafana**: Monitoring dashboard (port 3000)
- **prometheus**: Metrics collection (port 9090)
- **redis**: Caching layer (port 6379)
- **nginx**: Reverse proxy (port 80)

### Production Deployment Checklist

- [ ] Environment variables configured
- [ ] Database connections secured
- [ ] API authentication enabled
- [ ] HTTPS certificates installed
- [ ] Monitoring alerts configured
- [ ] Backup strategy implemented
- [ ] Scaling policies defined
- [ ] Security scanning completed

### Cloud Deployment Options

#### AWS
```bash
# ECS deployment
aws ecs create-service --cluster ml-cluster --service-name cell-phone-api

# Lambda deployment (serverless)
serverless deploy --stage prod
```

#### Google Cloud Platform
```bash
# Cloud Run deployment
gcloud run deploy cell-phone-api --image gcr.io/project/cell-phone-predictor
```

#### Azure
```bash
# Container Instances
az container create --resource-group ml-rg --name cell-phone-api
```

## 👨‍💻 Development Guide

### Setting Up Development Environment

```bash
# Clone repository
git clone https://github.com/your-username/cell-phone-price-prediction.git
cd cell-phone-price-prediction

# Create development environment
python -m venv dev-env
source dev-env/bin/activate  # Linux/Mac
# or
dev-env\Scripts\activate  # Windows

# Install development dependencies
pip install -r requirements.txt
pip install -e .

# Install pre-commit hooks
pre-commit install
```

### Code Quality Standards

**Linting**: flake8
```bash
flake8 src/ --max-line-length=127
```

**Formatting**: black
```bash
black src/ tests/
```

**Type Checking**: mypy (optional)
```bash
mypy src/
```

### Testing

**Run all tests**:
```bash
pytest tests/ -v --cov=src
```

**Run specific test categories**:
```bash
# API tests only
pytest tests/test_api.py -v

# Model tests only
pytest tests/test_models.py -v

# Integration tests
pytest tests/test_integration.py -v
```

**Test Coverage Requirements**:
- Minimum 80% code coverage
- All API endpoints tested
- Model training pipeline tested
- Error handling tested

### Adding New Models

1. **Create model class** in `src/models/`
2. **Add to model registry** in `src/step6_model_training.py`
3. **Update configuration** in `config/config.yaml`
4. **Add tests** in `tests/test_models.py`
5. **Update documentation**

Example:
```python
# src/models/custom_model.py
class CustomModel:
    def __init__(self, **params):
        self.params = params
    
    def fit(self, X, y):
        # Training logic
        pass
    
    def predict(self, X):
        # Prediction logic
        pass
```

### Adding New Features

1. **Feature engineering** in `src/step4_feature_engineering.py`
2. **Update preprocessing** in `src/step5_preprocessing.py`
3. **Add feature tests**
4. **Update API schema** if needed
5. **Document feature importance**

### Monitoring Extensions

**Adding Custom Metrics**:
```python
# src/mlops/model_monitoring.py
def log_custom_metric(self, metric_name, value):
    """Log custom business metric"""
    # Implementation
    pass
```

**Adding New Drift Detectors**:
```python
# src/mlops/drift_detectors.py
class CustomDriftDetector:
    def detect_drift(self, reference_data, new_data):
        # Custom drift detection logic
        pass
```

## 🔧 Troubleshooting

### Common Issues

#### 1. MLflow Database Issues
```bash
# Reset MLflow database
rm mlflow.db
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

#### 2. Model Loading Errors
```bash
# Check model file integrity
python -c "
import pickle
with open('models/best_model.pkl', 'rb') as f:
    model = pickle.load(f)
print('Model loaded successfully')
"
```

#### 3. API Service Issues
```bash
# Check API health
curl http://localhost:8000/health

# View API logs
python src/mlops/api.py --log-level debug
```

#### 4. Docker Issues
```bash
# Rebuild containers
docker-compose down
docker-compose build --no-cache
docker-compose up -d

# Check container logs
docker-compose logs ml-api
```

#### 5. Memory Issues
```bash
# Monitor memory usage
python -c "
import psutil
print(f'Memory usage: {psutil.virtual_memory().percent}%')
"

# Reduce model complexity in config.yaml
training:
  hyperparameter_tuning:
    n_iter: 10  # Reduce from 20
```

### Performance Optimization

#### Model Training
- Use feature selection to reduce dimensionality
- Implement early stopping for tree-based models
- Use cross-validation with fewer folds for faster training
- Cache preprocessed data

#### API Performance
- Implement model caching
- Use async endpoints for batch predictions
- Add request/response compression
- Implement connection pooling

#### Memory Management
- Use joblib for model serialization
- Implement model lazy loading
- Clear unused variables in training pipeline
- Use generators for large datasets

### Debugging Tips

#### Enable Debug Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

#### Profile Code Performance
```python
import cProfile
cProfile.run('your_function()')
```

#### Monitor Resource Usage
```python
import psutil
import time

def monitor_resources():
    while True:
        cpu = psutil.cpu_percent()
        memory = psutil.virtual_memory().percent
        print(f"CPU: {cpu}%, Memory: {memory}%")
        time.sleep(5)
```

## 🤝 Contributing

### Contribution Guidelines

1. **Fork the repository**
2. **Create feature branch**: `git checkout -b feature/amazing-feature`
3. **Make changes** following code quality standards
4. **Add tests** for new functionality
5. **Update documentation**
6. **Commit changes**: `git commit -m 'Add amazing feature'`
7. **Push to branch**: `git push origin feature/amazing-feature`
8. **Open Pull Request**

### Code Review Process

- All PRs require at least one review
- Automated tests must pass
- Code coverage must not decrease
- Documentation must be updated
- Performance impact assessed

### Development Workflow

```bash
# 1. Sync with main branch
git checkout main
git pull origin main

# 2. Create feature branch
git checkout -b feature/new-model-algorithm

# 3. Make changes and test
python -m pytest tests/
black src/ tests/
flake8 src/

# 4. Commit and push
git add .
git commit -m "feat: add new model algorithm"
git push origin feature/new-model-algorithm

# 5. Create pull request
# Use GitHub UI or gh CLI
```

### Issue Reporting

When reporting issues, please include:
- Python version and OS
- Complete error traceback
- Steps to reproduce
- Expected vs actual behavior
- Relevant configuration files

## 📚 Additional Resources

### Documentation
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Docker Documentation](https://docs.docker.com/)

### Learning Resources
- [MLOps Best Practices](https://ml-ops.org/)
- [Machine Learning Engineering](https://github.com/microsoft/MLOps)
- [FastAPI Tutorial](https://fastapi.tiangolo.com/tutorial/)
- [MLflow Tutorial](https://mlflow.org/docs/latest/tutorials-and-examples/index.html)

### Community
- [MLOps Community](https://mlops.community/)
- [FastAPI Discord](https://discord.gg/VQjSZaeJmf)
- [MLflow Slack](https://mlflow-users.slack.com/)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Scikit-learn** for machine learning algorithms
- **MLflow** for experiment tracking
- **FastAPI** for API framework
- **Docker** for containerization
- **GitHub Actions** for CI/CD

---

## 📞 Support

For support and questions:
- 📧 Email: your-email@example.com
- 💬 GitHub Issues: [Create an issue](https://github.com/your-username/cell-phone-price-prediction/issues)
- 📖 Documentation: [Project Wiki](https://github.com/your-username/cell-phone-price-prediction/wiki)

---

**Made with ❤️ for the MLOps community**