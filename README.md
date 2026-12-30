# 🍬 SugarSense – Diabetes Prediction System

SugarSense is a Machine Learning-based web application that predicts the likelihood of diabetes using health parameters. It uses a trained Random Forest Classifier and provides an interactive interface built with Streamlit.

## 🚀 Features

- Diabetes prediction using Machine Learning.
- Random Forest Classification algorithm.
- StandardScaler for feature scaling.
- Interactive health parameter input.
- Prediction results and risk assessment.
- User-friendly Streamlit interface.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Joblib
- Matplotlib
- Seaborn

## 📂 Project Structure

```text
DISEASE-PREDICTION-MODEL/
│
├── dataset/
│   └── diabetes.csv
├── model/
│   ├── disease_model.pkl
│   └── scaler.pkl
├── .streamlit/
│   └── config.toml
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/24051324-tech/DISEASE-PREDICTION-MODEL.git
```

2. Navigate to the project directory:

```bash
cd DISEASE-PREDICTION-MODEL
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## 🧠 Machine Learning Model

- Algorithm: Random Forest Classifier
- Number of estimators: 500
- Maximum depth: 12
- Feature scaling: StandardScaler
- Dataset: Pima Indians Diabetes Dataset

## 📊 Model Performance

The current training run achieved an accuracy of approximately **75%** on the held-out test set.

## ⚠️ Disclaimer

This project is developed for educational purposes only. Predictions are not medical diagnoses and should not replace professional medical advice.

## 👩‍💻 Author

**Ditsa Basu**

GitHub: [24051324-tech](https://github.com/24051324-tech)