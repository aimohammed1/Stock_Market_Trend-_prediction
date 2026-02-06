# Stock Trend Predictor

## Overview
A complete end-to-end Machine Learning project that predicts stock market trends using historical data.

## Project Structure
```
Stock Market Trend Prediction/
├── data/
│   └── all_stocks_5yr.csv
├── models/
│   └── best_model.pkl
├── stock_analysis.ipynb
├── train.py
├── app.py
└── templates/
    └── index.html
```

## Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn flask joblib
```

## Usage

### 1. Explore Data (Jupyter Notebook)
```bash
jupyter notebook stock_analysis.ipynb
```

### 2. Train Model
```bash
python train.py
```

### 3. Run Web Application
```bash
python app.py
```
Then open your browser to `http://localhost:5000`

## Features
- Data cleaning and preprocessing
- Visual analysis of stock trends
- Two ML models (Linear Regression & Random Forest)
- Performance metrics (MSE, R² Score)
- Web interface for predictions
