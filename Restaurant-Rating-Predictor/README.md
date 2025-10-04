# Restaurant Rating Predictor

This is a Streamlit app that predicts the rating class of a restaurant based on a few details.  
The prediction is done using a machine learning model trained with scikit-learn.

## Features
- Input the average cost for two, table booking option, online delivery option, and price range.
- Preprocessing handled with a saved scaler.
- Predicts restaurant rating instantly with a trained ML model.

## Model Development
- Explored the dataset to understand factors affecting restaurant ratings.
- Did feature engineering: handled missing values, converted categorical data, and scaled numerical features.
- Trained and tested multiple models (Decision Tree, Random Forest, etc.) to compare performance.
- Used GridSearchCV for hyperparameter tuning.
- Chose the best model and saved it along with the preprocessing scaler for deployment.

## Installation
```bash
pip install -r requirements.txt
streamlit run app.py
