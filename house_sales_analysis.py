#!/usr/bin/env python3
"""
House Sales in King County, USA - Data Analysis & Machine Learning Script

This script performs comprehensive analysis of house sales data from King County, Washington
to predict house prices using various machine learning techniques.

Author: [Your Name]
Date: 2024
"""

import warnings
warnings.filterwarnings('ignore')

# Core libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine learning libraries
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_data():
    """Load the house sales dataset from the URL."""
    print("Loading dataset...")
    filepath = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DA0101EN-SkillsNetwork/labs/FinalModule_Coursera/data/kc_house_data_NaN.csv'
    df = pd.read_csv(filepath, header=0)
    print(f"Dataset loaded successfully! Shape: {df.shape}")
    return df

def data_wrangling(df):
    """Perform data cleaning and preprocessing."""
    print("\nPerforming data wrangling...")
    
    # Remove unnecessary columns
    df = df.drop(["id", "Unnamed: 0"], axis=1)
    print(f"After removing columns: {df.shape}")
    
    # Handle missing values
    print(f"Missing values in bedrooms: {df['bedrooms'].isnull().sum()}")
    print(f"Missing values in bathrooms: {df['bathrooms'].isnull().sum()}")
    
    # Replace missing values with mean
    df['bedrooms'] = df['bedrooms'].fillna(df['bedrooms'].mean())
    df['bathrooms'] = df['bathrooms'].fillna(df['bathrooms'].mean())
    
    print("Missing values handled successfully!")
    return df

def exploratory_data_analysis(df):
    """Perform exploratory data analysis."""
    print("\nPerforming exploratory data analysis...")
    
    # Basic statistics
    print("\nDataset Info:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Floor distribution
    print("\nFloor distribution:")
    print(df["floors"].value_counts().to_frame())
    
    # Feature correlation with price
    numeric_data = df._get_numeric_data()
    price_correlation = numeric_data.corr()["price"].sort_values(ascending=False)
    print("\nTop 10 features correlation with price:")
    print(price_correlation.head(10))
    
    return price_correlation

def create_visualizations(df):
    """Create key visualizations."""
    print("\nCreating visualizations...")
    
    # Set up the plotting area
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Price distribution by waterfront view
    sns.boxplot(data=df, x="waterfront", y="price", ax=axes[0, 0])
    axes[0, 0].set_title("Price Distribution by Waterfront View")
    axes[0, 0].set_xlabel("Waterfront View (0=No, 1=Yes)")
    axes[0, 0].set_ylabel("Price ($)")
    
    # Correlation between sqft_above and price
    sns.regplot(data=df, x="sqft_above", y="price", ax=axes[0, 1])
    axes[0, 1].set_title("Correlation between Square Footage Above and Price")
    axes[0, 1].set_xlabel("Square Footage Above")
    axes[0, 1].set_ylabel("Price ($)")
    
    # Price distribution
    axes[1, 0].hist(df['price'], bins=50, alpha=0.7, color='skyblue')
    axes[1, 0].set_title("Price Distribution")
    axes[1, 0].set_xlabel("Price ($)")
    axes[1, 0].set_ylabel("Frequency")
    
    # Living space vs price
    sns.scatterplot(data=df, x="sqft_living", y="price", alpha=0.6, ax=axes[1, 1])
    axes[1, 1].set_title("Living Space vs Price")
    axes[1, 1].set_xlabel("Square Footage Living")
    axes[1, 1].set_ylabel("Price ($)")
    
    plt.tight_layout()
    plt.savefig('house_sales_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualizations saved as 'house_sales_analysis.png'")

def build_models(df):
    """Build and evaluate multiple machine learning models."""
    print("\nBuilding machine learning models...")
    
    # Prepare features and target
    features_list = ["floors", "waterfront", "lat", "bedrooms", "sqft_basement", 
                    "view", "bathrooms", "sqft_living15", "sqft_above", "grade", "sqft_living"]
    
    X = df[features_list]
    Y = df['price']
    
    # Split data
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.15, random_state=1)
    print(f"Training samples: {x_train.shape[0]}")
    print(f"Test samples: {x_test.shape[0]}")
    
    # Initialize results dictionary
    results = {}
    
    # 1. Simple Linear Regression
    print("\n1. Simple Linear Regression...")
    lm_simple = LinearRegression()
    X_simple = df[["sqft_living"]]
    lm_simple.fit(X_simple, Y)
    r2_simple = lm_simple.score(X_simple, Y)
    results['Simple Linear'] = r2_simple
    print(f"R² Score: {r2_simple:.4f}")
    
    # 2. Multiple Linear Regression
    print("\n2. Multiple Linear Regression...")
    lm_multiple = LinearRegression()
    lm_multiple.fit(X, Y)
    r2_multiple = lm_multiple.score(X, Y)
    results['Multiple Linear'] = r2_multiple
    print(f"R² Score: {r2_multiple:.4f}")
    
    # 3. Ridge Regression
    print("\n3. Ridge Regression...")
    ridge_model = Ridge(alpha=0.1)
    ridge_model.fit(x_train, y_train)
    r2_ridge = ridge_model.score(x_test, y_test)
    results['Ridge'] = r2_ridge
    print(f"R² Score: {r2_ridge:.4f}")
    
    # 4. Ridge with Polynomial Features
    print("\n4. Ridge with Polynomial Features...")
    pr = PolynomialFeatures(degree=2)
    x_train_pr = pr.fit_transform(x_train)
    x_test_pr = pr.transform(x_test)
    
    ridge_poly = Ridge(alpha=0.1)
    ridge_poly.fit(x_train_pr, y_train)
    r2_ridge_poly = ridge_poly.score(x_test_pr, y_test)
    results['Ridge+Poly'] = r2_ridge_poly
    print(f"R² Score: {r2_ridge_poly:.4f}")
    
    # 5. Grid Search with Linear Regression
    print("\n5. Grid Search with Linear Regression...")
    pipe_linear = Pipeline([
        ('scale', StandardScaler()),
        ('poly', PolynomialFeatures(include_bias=False)),
        ('model', LinearRegression())
    ])
    
    param_grid_linear = {'poly__degree': [1, 2, 3, 4, 5]}
    grid_search_linear = GridSearchCV(pipe_linear, param_grid_linear, cv=5, scoring='r2')
    grid_search_linear.fit(x_train, y_train)
    
    best_model_linear = grid_search_linear.best_estimator_
    yhat_linear = best_model_linear.predict(x_test)
    r2_linear_test = r2_score(y_test, yhat_linear)
    results['Linear+Grid'] = r2_linear_test
    print(f"Best degree: {grid_search_linear.best_params_['poly__degree']}")
    print(f"R² Score: {r2_linear_test:.4f}")
    
    # 6. Grid Search with Ridge Regression
    print("\n6. Grid Search with Ridge Regression...")
    pipe_ridge = Pipeline([
        ('scale', StandardScaler()),
        ('poly', PolynomialFeatures(include_bias=False)),
        ('model', Ridge())
    ])
    
    param_grid_ridge = {
        'poly__degree': [2],
        'model__alpha': [0.01, 0.1, 1, 10, 100]
    }
    
    grid_search_ridge = GridSearchCV(pipe_ridge, param_grid_ridge, cv=5, scoring='r2')
    grid_search_ridge.fit(x_train, y_train)
    
    best_model_ridge = grid_search_ridge.best_estimator_
    yhat_ridge = best_model_ridge.predict(x_test)
    r2_ridge_test = r2_score(y_test, yhat_ridge)
    results['Ridge+Grid'] = r2_ridge_test
    print(f"Best alpha: {grid_search_ridge.best_params_['model__alpha']}")
    print(f"R² Score: {r2_ridge_test:.4f}")
    
    # 7. Grid Search with ElasticNet
    print("\n7. Grid Search with ElasticNet...")
    pipe_elastic = Pipeline([
        ('scale', StandardScaler()),
        ('poly', PolynomialFeatures(include_bias=False)),
        ('model', ElasticNet(max_iter=10000))
    ])
    
    param_grid_elastic = {
        'poly__degree': [2],
        'model__alpha': [0.01, 0.1, 1, 10, 100],
        'model__l1_ratio': [0.1, 0.5, 0.7, 0.9, 1.0]
    }
    
    grid_search_elastic = GridSearchCV(pipe_elastic, param_grid_elastic, cv=5, scoring='r2', n_jobs=-1)
    grid_search_elastic.fit(x_train, y_train)
    
    best_model_elastic = grid_search_elastic.best_estimator_
    yhat_elastic = best_model_elastic.predict(x_test)
    r2_elastic_test = r2_score(y_test, yhat_elastic)
    results['ElasticNet+Grid'] = r2_elastic_test
    print(f"Best alpha: {grid_search_elastic.best_params_['model__alpha']}")
    print(f"Best l1_ratio: {grid_search_elastic.best_params_['model__l1_ratio']}")
    print(f"R² Score: {r2_elastic_test:.4f}")
    
    return results, best_model_elastic

def evaluate_model(model, x_test, y_test):
    """Evaluate the best model with additional metrics."""
    print("\nEvaluating best model...")
    
    y_pred = model.predict(x_test)
    
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    print(f"R² Score: {r2:.4f}")
    print(f"Mean Squared Error: {mse:.2f}")
    print(f"Root Mean Squared Error: {rmse:.2f}")
    print(f"Mean Absolute Error: {mae:.2f}")
    
    return {'R2': r2, 'MSE': mse, 'RMSE': rmse, 'MAE': mae}

def plot_results(results):
    """Plot model performance comparison."""
    print("\nCreating performance comparison plot...")
    
    models = list(results.keys())
    scores = list(results.values())
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(models, scores, color='skyblue', alpha=0.7)
    plt.title('Model Performance Comparison', fontsize=16, fontweight='bold')
    plt.xlabel('Models', fontsize=12)
    plt.ylabel('R² Score', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Performance comparison saved as 'model_performance_comparison.png'")

def main():
    """Main function to run the complete analysis."""
    print("="*60)
    print("HOUSE SALES IN KING COUNTY - DATA ANALYSIS & ML")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Data wrangling
    df = data_wrangling(df)
    
    # Exploratory data analysis
    price_correlation = exploratory_data_analysis(df)
    
    # Create visualizations
    create_visualizations(df)
    
    # Build and evaluate models
    results, best_model = build_models(df)
    
    # Plot results
    plot_results(results)
    
    # Print summary
    print("\n" + "="*60)
    print("ANALYSIS SUMMARY")
    print("="*60)
    
    print("\nModel Performance Ranking:")
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    for i, (model, score) in enumerate(sorted_results, 1):
        print(f"{i}. {model}: {score:.4f}")
    
    print(f"\nBest Model: {sorted_results[0][0]}")
    print(f"Best R² Score: {sorted_results[0][1]:.4f}")
    
    print("\nTop 5 Features by Correlation with Price:")
    print(price_correlation.head(6)[1:])  # Exclude 'price' itself
    
    print("\nKey Findings:")
    print("1. Living space (sqft_living) is the strongest predictor of house price")
    print("2. House grade and condition significantly impact price")
    print("3. Waterfront properties show higher price variability")
    print("4. Polynomial features improve model performance")
    print("5. Regularization helps prevent overfitting")
    
    print("\nAnalysis completed successfully!")
    print("="*60)

if __name__ == "__main__":
    main()
