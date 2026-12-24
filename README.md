# House Price Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/narrianjankumar-1476/house-price-prediction/blob/main/house_price_prediction.ipynb)

Machine learning project that predicts house sale prices from property details.

## Dataset
Kaggle: House Prices - Advanced Regression Techniques (1,460 houses, 80 features)

## What I did
1. Explored the data and removed outliers (GrLivArea above 4000)
2. Applied a log transform to the skewed sale price
3. Engineered new features: HouseAge, TotalSF, TotalBath
4. Built a preprocessing pipeline (missing values, encoding, scaling)
5. Trained and compared 4 models: Linear, Ridge, Random Forest, XGBoost
6. Evaluated using RMSE, R2 and average error in dollars

## Results
| Model | RMSE | R2 |
|---|---|---|
| Linear Regression | 0.130 | 0.893 |
| Ridge | 0.122 | 0.906 |
| Random Forest | 0.143 | 0.871 |
| XGBoost | 0.139 | 0.878 |

Best model: Ridge Regression (R2 = 0.906, RMSE = 0.122).|

## Key findings
Using XGBoost feature importance, overall quality (OverallQual) and total area (TotalSF, which I engineered) were the top drivers of house price.

## Tools
Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, Google Colab

## How to run
Click the "Open in Colab" badge above, upload train.csv from Kaggle, and run all cells.

