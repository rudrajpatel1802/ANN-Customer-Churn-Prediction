# 📊 ANN Customer Churn Prediction — Deep Learning

**An Artificial Neural Network-based Customer Churn Prediction System powered by TensorFlow, Keras and Streamlit.**

This project focuses on predicting customer churn in a telecommunications company using Deep Learning. It uses an Artificial Neural Network (ANN) to analyse customer information, subscription details, service usage and billing patterns to identify customers who are likely to discontinue their services.

The system includes data preprocessing, exploratory data analysis, ANN model development, performance evaluation and an interactive Streamlit application for real-time customer churn prediction.

The primary objective is to help businesses identify customers at risk of leaving and support data-driven customer retention strategies.

## 🚀 Key Features

- **Exploratory Data Analysis:** Analyses customer demographics, subscription patterns, billing information and churn distribution.
- **Data Preprocessing:** Handles missing values, categorical encoding and feature scaling.
- **Artificial Neural Network:** Implements a multi-layer neural network using TensorFlow and Keras.
- **Class Imbalance Handling:** Uses class weighting to improve the detection of churn customers.
- **Dropout Regularization:** Applies dropout layers to reduce overfitting.
- **Early Stopping:** Monitors validation loss and restores the best model weights.
- **Threshold Optimization:** Tunes the classification threshold using validation F1-score.
- **Model Evaluation:** Evaluates performance using accuracy, precision, recall, F1-score, ROC-AUC and Average Precision.
- **Model Persistence:** Saves the trained ANN model and preprocessing objects for future predictions.
- **Interactive Prediction:** Provides a Streamlit interface for entering customer details and predicting churn probability.

## 🏗️ Architecture

```text
                 ┌────────────────────────────────┐
                 │        Customer Dataset        │
                 │     IBM Telco Customer Churn   │
                 └────────────────┬───────────────┘
                                  │
                                  ▼
                 ┌────────────────────────────────┐
                 │       Data Preprocessing       │
                 │                                │
                 │  Missing Value Handling        │
                 │  One-Hot Encoding              │
                 │  Feature Scaling               │
                 └────────────────┬───────────────┘
                                  │
                                  ▼
                 ┌────────────────────────────────┐
                 │       ANN Model Training       │
                 │                                │
                 │  Input Layer (45 Features)     │
                 │  Dense Layer (32 Neurons)      │
                 │  Dropout (0.3)                 │
                 │  Dense Layer (16 Neurons)      │
                 │  Dropout (0.2)                 │
                 │  Output Layer (Sigmoid)        │
                 └────────────────┬───────────────┘
                                  │
                                  ▼
                 ┌────────────────────────────────┐
                 │        Model Evaluation        │
                 │                                │
                 │  Accuracy, Precision, Recall   │
                 │  F1-Score, ROC-AUC, PR-AUC     │
                 └────────────────┬───────────────┘
                                  │
                                  ▼
                 ┌────────────────────────────────┐
                 │       Saved Model Files        │
                 │                                │
                 │  churn_ann.keras               │
                 │  preprocessing.pkl             │
                 └────────────────┬───────────────┘
                                  │
                                  ▼
                 ┌────────────────────────────────┐
                 │       Streamlit Application    │
                 │                                │
                 │  Customer Information Input    │
                 │  Churn Prediction              │
                 │  Churn Probability             │
                 └────────────────────────────────┘
```

### Project Components

| File / Directory | Description |
|---|---|
| `Dataset/` | Contains the IBM Telco Customer Churn dataset |
| `notebooks/` | Contains the Jupyter Notebook for EDA, preprocessing, training and evaluation |
| `models/churn_ann.keras` | Saved trained Artificial Neural Network |
| `models/preprocessing.pkl` | Stores the scaler, imputer, feature columns and prediction threshold |
| `app.py` | Streamlit application for interactive customer churn prediction |
| `requirements.txt` | Contains the required Python dependencies |
| `README.md` | Project documentation |

## 🛠️ Technology Stack

- **Programming Language:** Python
- **Deep Learning Framework:** TensorFlow, Keras
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Model Evaluation:** Scikit-learn Metrics
- **Model Persistence:** Keras, Joblib
- **Frontend:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code

## 📂 Dataset Information

**IBM Telco Customer Churn Dataset**

The dataset contains telecommunications customer information, including demographics, subscribed services, contract details and billing information.

| Dataset Property | Details |
|---|---|
| Total Records | 7,043 |
| Original Columns | 21 |
| Input Features After Encoding | 45 |
| Target Variable | Churn |
| Training Records | 5,634 |
| Testing Records | 1,409 |

### Target Variable

- **0 – No Churn:** Customer continues using the services.
- **1 – Churn:** Customer has discontinued the services.

The dataset contains an imbalance between churn and non-churn customers. Class weighting was therefore applied during ANN training to improve the model's ability to identify churn cases.

## ⚙️ Data Preprocessing

The following preprocessing operations were performed:

1. **Feature Removal:** Removed the `customerID` column because it does not provide meaningful predictive information.
2. **Data Type Conversion:** Converted `TotalCharges` into a numeric format.
3. **Missing Value Handling:** Applied median imputation.
4. **Categorical Encoding:** Used One-Hot Encoding to convert categorical features into numerical representations.
5. **Target Encoding:** Converted Churn values into binary labels.
6. **Train-Test Split:** Divided the dataset into 80% training and 20% testing data using stratification.
7. **Feature Scaling:** Applied StandardScaler to standardize numerical feature values.

## 🧠 ANN Model Architecture

The project implements a feedforward Artificial Neural Network using TensorFlow and Keras.

### Network Structure

| Layer | Neurons | Activation |
|---|---:|---|
| Input Layer | 45 | - |
| Hidden Layer 1 | 32 | ReLU |
| Dropout Layer | - | 0.3 |
| Hidden Layer 2 | 16 | ReLU |
| Dropout Layer | - | 0.2 |
| Output Layer | 1 | Sigmoid |

### Model Configuration

- **Optimizer:** Adam
- **Loss Function:** Binary Crossentropy
- **Evaluation Metric:** Accuracy
- **Batch Size:** 32
- **Maximum Epochs:** 50
- **Early Stopping:** Patience of 5 epochs
- **Class Weighting:** Balanced class weights
- **Prediction Threshold:** 0.51

### Regularization and Optimization

- **Dropout:** Randomly disables selected neurons during training to reduce overfitting.
- **Early Stopping:** Stops training when validation loss stops improving.
- **Class Weighting:** Gives additional importance to the minority churn class.
- **Threshold Tuning:** Selects a classification threshold using validation F1-score.

## 📊 Model Performance

The final ANN model achieved the following results on the test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 74.80% |
| Churn Precision | 52% |
| Churn Recall | 73.8% |
| Churn F1-Score | 61% |
| ROC-AUC | 82.91% |
| Average Precision (PR-AUC) | 61.31% |

### Confusion Matrix

```text
                 Predicted
                 No Churn  Churn

Actual No Churn     778     257
Actual Churn         98     276
```

### Performance Analysis

- The model correctly identifies approximately 74% of actual churn customers.
- Churn recall of 73.8% indicates that the model detects a substantial proportion of customers who leave.
- ROC-AUC of 82.91% indicates good ability to distinguish between churn and non-churn customers.
- Class weighting helps address the imbalance in the original dataset.

## ▶️ Running the Project

### 1. Clone the Repository

```bash
git clone https://github.com/rudrajpatel1802/ANN_Customer_Churn.git
cd ANN_Customer_Churn
```

### 2. Create a Virtual Environment

```bash
python -m venv ml-env
```

### 3. Activate the Environment

**Windows:**

```bash
ml-env\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

### 6. Make a Prediction

1. Enter the customer's personal information.
2. Select subscription and service details.
3. Enter billing information.
4. Submit the customer details.
5. View the predicted churn result and probability.

**Note:** The trained model and preprocessing files must be present in the `models/` directory before launching the application.

## 💻 Model Training

The ANN model was developed and trained in a Jupyter Notebook.

To explore the complete implementation, open:

```text
notebooks/ann_customer_churn.ipynb
```

The notebook contains:

- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Feature Engineering
- ANN Model Development
- Model Training
- Class Weighting
- Dropout Regularization
- Threshold Optimization
- Model Evaluation
- Model Saving

## ⚠️ Known Limitations

- **Dataset Imbalance:** The original dataset contains fewer churn customers than non-churn customers.
- **Prediction Precision:** The model can incorrectly classify non-churn customers as churn, so retention decisions should not rely solely on its predictions.
- **Dataset Limitations:** The model is trained on a specific telecommunications dataset and may not generalize to every business.
- **Threshold Dependence:** Prediction results depend on the selected classification threshold.
- **Model Generalization:** Performance should be validated on additional unseen datasets before real-world business deployment.
- **Evaluation Limitation:** The test set was used during experimentation, so the reported metrics should be treated as experimental results rather than an untouched final benchmark.

## 🔮 Future Enhancements

- Experiment with deeper ANN architectures.
- Perform hyperparameter optimization.
- Compare ANN performance with Random Forest, XGBoost and other machine learning algorithms.
- Implement SHAP or other explainable AI techniques to understand churn predictions.
- Improve prediction precision while maintaining good churn recall.
- Deploy the application using Streamlit Community Cloud.
- Integrate a database to store customer information and prediction history.
- Develop a customer retention recommendation system based on predicted churn risk.

## 👨‍💻 Author

**Rudra Patel**

- GitHub: https://github.com/rudrajpatel1802

---

*Built to explore the application of Artificial Neural Networks and Deep Learning in solving real-world business problems through customer churn prediction.*
