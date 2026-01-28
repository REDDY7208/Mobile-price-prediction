# Cell Phone Price Prediction - Complete Machine Learning Pipeline

## Overview
This project predicts cell phone prices using specifications like RAM, storage, battery, camera, screen size, and processor.

## Machine Learning Pipeline Steps

### 1. Data Loading & Exploration
- Load the dataset
- Check data shape, info, and basic statistics
- Identify missing values
- Understand data types

### 2. Data Cleaning
#### Types of Data Cleaning:
- **Missing Value Treatment**: Handle null/empty values
- **Duplicate Removal**: Remove duplicate records
- **Outlier Detection**: Identify and handle extreme values
- **Data Type Conversion**: Convert to appropriate data types
- **Inconsistent Data**: Fix formatting issues

### 3. Exploratory Data Analysis (EDA)
- Statistical summary
- Distribution analysis
- Correlation analysis
- Feature relationships visualization

### 4. Feature Engineering
- **Categorical Encoding**: Convert categorical variables to numerical
- **Feature Scaling**: Normalize/standardize numerical features
- **Feature Selection**: Select most important features
- **New Feature Creation**: Create derived features if needed

### 5. Data Preprocessing
- Handle categorical variables (Label Encoding, One-Hot Encoding)
- Feature scaling (StandardScaler, MinMaxScaler)
- Train-test split

### 6. Model Selection & Training
#### Regression Models to Try:
- **Linear Regression**: Simple baseline model
- **Random Forest**: Ensemble method, handles non-linearity
- **Gradient Boosting**: XGBoost, LightGBM for better performance
- **Support Vector Regression**: For complex patterns
- **Neural Networks**: Deep learning approach

### 7. Model Evaluation
#### Regression Metrics:
- **MAE (Mean Absolute Error)**: Average absolute difference
- **MSE (Mean Squared Error)**: Penalizes large errors more
- **RMSE (Root Mean Squared Error)**: Same unit as target
- **R² Score**: Percentage of variance explained
- **MAPE (Mean Absolute Percentage Error)**: Percentage error

### 8. Model Optimization
- **Hyperparameter Tuning**: GridSearchCV, RandomizedSearchCV
- **Cross-Validation**: K-fold validation for robust evaluation
- **Feature Importance**: Identify most predictive features

### 9. Model Deployment Preparation
- Save the best model
- Create prediction pipeline
- Model interpretation and insights

## Target Variable
**price_inr** - Continuous numerical value (Regression Problem)

## Features for Prediction
- **ram_gb**: RAM capacity in GB
- **storage_gb**: Storage capacity in GB  
- **battery_mah**: Battery capacity in mAh
- **camera_mp**: Camera resolution in MP
- **screen_size_inch**: Screen size in inches
- **processor**: Processor type (categorical)
- **brand**: Phone brand (categorical)

## Expected Outcomes
- Accurate price prediction model
- Feature importance insights
- Model performance metrics
- Deployment-ready pipeline