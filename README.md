# House Sales in King County, USA - Data Analysis & Machine Learning Project

## 📊 Project Overview

This project analyzes house sales data from King County, Washington (including Seattle) to predict house prices using various machine learning techniques. The dataset contains information about houses sold between May 2014 and May 2015.

## 🎯 Objectives

- Perform comprehensive exploratory data analysis (EDA)
- Build and compare multiple machine learning models
- Predict house prices with high accuracy
- Identify key factors that influence house prices

## 📈 Dataset Description

The dataset contains the following features:

| Variable | Description |
|----------|-------------|
| `id` | A notation for a house |
| `date` | Date house was sold |
| `price` | Price is prediction target |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `sqft_living` | Square footage of the home |
| `sqft_lot` | Square footage of the lot |
| `floors` | Total floors (levels) in house |
| `waterfront` | House which has a view to a waterfront |
| `view` | Has been viewed |
| `condition` | How good the condition is overall |
| `grade` | Overall grade given to the housing unit |
| `sqft_above` | Square footage of house apart from basement |
| `sqft_basement` | Square footage of the basement |
| `yr_built` | Built Year |
| `yr_renovated` | Year when house was renovated |
| `zipcode` | Zip code |
| `lat` | Latitude coordinate |
| `long` | Longitude coordinate |
| `sqft_living15` | Living room area in 2015 |
| `sqft_lot15` | LotSize area in 2015 |

## 🔧 Technologies Used

- **Python 3.x**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical data visualization
- **Scikit-learn** - Machine learning algorithms
- **Jupyter Notebook** - Interactive development environment

## 📋 Project Structure

```
House_Sales_King_County/
├── README.md
├── requirements.txt
├── house_sales_analysis.ipynb
├── house_sales_analysis.py
└── data/
    └── kc_house_data_NaN.csv (downloaded automatically)
```

## 🚀 Getting Started

### Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/House_Sales_King_County.git
cd House_Sales_King_County
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Run the analysis:
```bash
# Option 1: Jupyter Notebook
jupyter notebook house_sales_analysis.ipynb

# Option 2: Python script
python house_sales_analysis.py
```

## 📊 Analysis Process

### 1. Data Wrangling
- Removed unnecessary columns (`id`, `Unnamed: 0`)
- Handled missing values in `bedrooms` and `bathrooms` columns
- Used mean imputation for missing values

### 2. Exploratory Data Analysis (EDA)
- Analyzed floor distribution
- Examined price outliers with waterfront view
- Explored correlation between `sqft_above` and price
- Identified most correlated features with price

### 3. Model Development
- **Simple Linear Regression**: Using `sqft_living` as single feature
- **Multiple Linear Regression**: Using multiple features
- **Polynomial Regression**: With degree optimization
- **Ridge Regression**: With regularization
- **ElasticNet Regression**: Combining L1 and L2 regularization

### 4. Model Evaluation
- Used train-test split (85% train, 15% test)
- Applied cross-validation for model selection
- Grid search for hyperparameter optimization
- R² score for model performance evaluation

## 🏆 Results

The best performing model achieved:
- **R² Score (CV)**: 0.742
- **R² Score (Test)**: 0.703
- **Best Model**: ElasticNet with polynomial features (degree=2, alpha=0.1, l1_ratio=0.1)

## 📈 Key Findings

1. **Most Important Features**: `sqft_living`, `grade`, `sqft_above`, `sqft_living15`
2. **Price Correlation**: Living space and grade are the strongest predictors
3. **Waterfront Effect**: Houses with waterfront views have higher prices and more outliers
4. **Model Performance**: Polynomial features significantly improve prediction accuracy

## 🔍 Model Comparison

| Model | R² Score (CV) | R² Score (Test) |
|-------|---------------|-----------------|
| Linear Regression | 0.731 | 0.712 |
| Ridge Regression | 0.740 | 0.711 |
| ElasticNet | 0.742 | 0.703 |

## 📝 Usage Examples

### Basic Usage
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline

# Load and prepare data
df = pd.read_csv('data/kc_house_data_NaN.csv')
# ... data preprocessing steps ...

# Train model
pipe = Pipeline([
    ('scale', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2)),
    ('model', ElasticNet(alpha=0.1, l1_ratio=0.1))
])

pipe.fit(X_train, y_train)
predictions = pipe.predict(X_test)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Contact

- **Author**: [Your Name]
- **Email**: [your.email@example.com]
- **LinkedIn**: [Your LinkedIn Profile]
- **GitHub**: [Your GitHub Profile]

## 🙏 Acknowledgments

- Dataset source: [Kaggle - House Sales in King County](https://www.kaggle.com/harlfoxem/housesalesprediction)
- IBM Skills Network for the course materials
- Scikit-learn documentation for machine learning guidance

## 📚 References

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)

---

**Note**: This project is for educational purposes and demonstrates various machine learning techniques for regression problems. The models should be further validated and tuned for production use.
