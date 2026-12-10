# Customer Churn Prediction

## Project Overview
Customer Churn Prediction is a machine learning application that predicts whether a customer is likely to leave a service or continue using it. The application allows users to enter customer information and generates a churn prediction along with a churn probability.

It also provides a Feature Importance Visualization to understand which features contribute most to the model.

## Features
- Customer information input form
- Customer churn prediction (Churn or Stay)
- Churn probability percentage
- Feature importance visualization
- Machine learning pipeline integration
- Interactive Streamlit interface
- Input validation

## Technologies Used
- Python 3.14
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

## Dataset
This project uses the IBM Telco Customer Churn dataset.
- Kaggle dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Input Features
The application takes the following six inputs:

- Gender
- Tenure (Months)
- Total Charges
- Contract
- Monthly Charges
- Online Security

Other required model features are assigned predefined default values within the application.

## Project Structure

```text
CHURN PREDICTION/
│
├── app.py
├── churn_pipeline.pkl
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
```

### 2. Navigate to the Project Folder

```bash
cd CHURN PREDICTION
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

Start the application using:

```bash
streamlit run app.py
```

The application will open in your browser.

## Prediction Output

The application provides:

- **Churn:** Customer is likely to leave the service.
- **Stay:** Customer is likely to continue using the service.
- **Churn Probability:** Percentage probability of customer churn.

## Feature Importance

The application visualizes feature importance scores through a bar chart, helping users understand which customer features contribute more to the model's predictions.

## Purpose

The purpose of this project is to use machine learning to identify customers who are at risk of leaving a service and support businesses in improving customer retention.