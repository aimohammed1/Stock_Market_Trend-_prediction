"""
Stock Market Trend Prediction - Training Script
Automatically trains models and saves the best one
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

def load_and_prepare_data():
    """Load and prepare the stock data for training"""
    print("Loading data...")
    data = pd.read_csv('all_stocks_5yr.csv')
    
    # Clean the data
    data_clean = data.dropna()
    data_clean['date'] = pd.to_datetime(data_clean['date'])
    
    # Feature engineering
    data_clean['price_range'] = data_clean['high'] - data_clean['low']
    data_clean['price_change'] = data_clean['close'] - data_clean['open']
    
    # Select features and target
    features = ['open', 'high', 'low', 'volume', 'price_range']
    target = 'close'
    
    X = data_clean[features]
    y = data_clean[target]
    
    print(f"Data loaded: {X.shape[0]} samples with {X.shape[1]} features")
    return X, y

def train_linear_regression(X_train, X_test, y_train, y_test):
    """Train and evaluate Linear Regression model"""
    print("\nTraining Linear Regression...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print(f"  MSE: {mse:.4f}")
    print(f"  R² Score: {r2:.4f}")
    print(f"  Accuracy: {r2 * 100:.2f}%")
    
    return model, mse, r2

def train_random_forest(X_train, X_test, y_train, y_test):
    """Train and evaluate Random Forest model"""
    print("\nTraining Random Forest...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10, n_jobs=-1)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print(f"  MSE: {mse:.4f}")
    print(f"  R² Score: {r2:.4f}")
    print(f"  Accuracy: {r2 * 100:.2f}%")
    
    return model, mse, r2

def save_best_model(lr_model, lr_r2, rf_model, rf_r2):
    """Save the best performing model"""
    # Create models directory if it doesn't exist
    if not os.path.exists('models'):
        os.makedirs('models')
    
    # Determine which model is better
    if rf_r2 > lr_r2:
        best_model = rf_model
        best_model_name = "Random Forest"
        best_score = rf_r2
    else:
        best_model = lr_model
        best_model_name = "Linear Regression"
        best_score = lr_r2
    
    # Save the best model
    model_path = 'models/best_model.pkl'
    joblib.dump(best_model, model_path)
    
    print(f"\n{'='*50}")
    print(f"Best Model: {best_model_name}")
    print(f"R² Score: {best_score:.4f}")
    print(f"Accuracy: {best_score * 100:.2f}%")
    print(f"Model saved to: {model_path}")
    print(f"{'='*50}")
    
    return best_model_name, best_score

def main():
    """Main training pipeline"""
    print("="*50)
    print("Stock Market Trend Prediction - Model Training")
    print("="*50)
    
    # Load and prepare data
    X, y = load_and_prepare_data()
    
    # Split data
    print("\nSplitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")
    
    # Train both models
    lr_model, lr_mse, lr_r2 = train_linear_regression(X_train, X_test, y_train, y_test)
    rf_model, rf_mse, rf_r2 = train_random_forest(X_train, X_test, y_train, y_test)
    
    # Save the best model
    save_best_model(lr_model, lr_r2, rf_model, rf_r2)
    
    print("\nTraining completed successfully!")

if __name__ == "__main__":
    main()
