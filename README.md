
# CarValue – Used Car Price Prediction

An end-to-end Machine Learning project that predicts used car prices using Linear Regression and provides an interactive web application built with Streamlit.

## Project Overview

CarValue estimates used car prices based on selected vehicle specifications.

The project covers the complete Machine Learning workflow, including data cleaning, Exploratory Data Analysis (EDA), feature engineering, feature selection, model training, evaluation, and deployment.

## Live Application

Coming soon – Streamlit Community Cloud deployment.

## Features

- Exploratory Data Analysis and data visualization
- Data cleaning and feature engineering
- Correlation analysis and feature selection
- Linear Regression model
- 5-Fold Cross-Validation
- Interactive price prediction interface
- Model serialization using Joblib

## Selected Model Features

The final Linear Regression model uses six features:

- Engine Size
- Horsepower
- Car Width
- Front-Wheel Drive (FWD)
- Rear-Wheel Drive (RWD)
- Number of Doors (Four)

## Model Performance

| Evaluation Metric | Result |
|---|---:|
| Test R² Score | 0.8267 |
| Test MAE | 2,447.81 |
| Test RMSE | 3,594.85 |
| 5-Fold CV Average R² | 0.7889 |
| 5-Fold CV Average MAE | 2,162.47 |

Note: The original test split was used during iterative feature selection. These results should therefore be interpreted as project evaluation results rather than an independent final benchmark.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
Used-Car-Price-Prediction/
│
├── Dataset/
│   └── CarPrice.csv
├── notebooks/
│   └── car_price_prediction.ipynb
├── app.py
├── car_price_model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate into the project

```bash
cd Used-Car-Price-Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

## Limitations

- Predictions are based on the features selected during model development.
- The model is trained on a relatively small dataset of 205 records.
- Predictions are estimates, not guaranteed real-world market valuations.
- The original dataset's price units are retained.

## Author

Moeed Khan

GitHub: [TheMoeedKhan-AMK](https://github.com/TheMoeedKhan-AMK)
