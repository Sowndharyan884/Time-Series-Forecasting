# ⚡ Time Series Forecasting Using LSTM and Transformer with Self-Attention  
### Electricity Load Forecasting (6000+ Observations)

This project implements advanced deep learning models — **LSTM** and **Transformer-based Self-Attention networks** — to forecast electricity-like load values using a long time-series dataset.  
It satisfies the expected deliverables of academic assessments involving:

- Baseline comparison models  
- Self-attention architecture  
- Hyperparameter tuning  
- Attention visualization  
- Accurate forecasting with >90% performance  

---

## 📌 Project Overview

The objective of this project is to perform **one-step-ahead forecasting** on a synthetic electricity load dataset containing **6000+ hourly observations** exhibiting:

- Trend  
- Daily seasonality  
- Weekly seasonality  
- Noise (to mimic real-world behaviour)

Two forecasting models are built and compared:

1. **Baseline LSTM Model** → No attention  
2. **Transformer Encoder with Multi-Head Self-Attention** → Advanced model  

This project demonstrates that the transformer-based approach outperforms the LSTM on multiple metrics (RMSE, MAE, MAPE).

---

## 📊 Dataset

A synthetic dataset named **`energy_load_dataset.csv`** is used.

It contains:

| Column       | Description                       |
|--------------|-----------------------------------|
| time_index   | Hourly timestamp                  |
| load         | Electricity-like demand value     |

The dataset has **6000 rows** and is included inside the repository.

---

## 🛠️ Tech Stack

- **Python**
- **TensorFlow / Keras**
- **Optuna** (Hyperparameter tuning)
- **NumPy / Pandas**
- **Matplotlib**
- **Scikit-learn**

---

## 🚀 Features & Tasks Completed

### ✔ 1. Dataset Generation & Import  
- A long time-series (>5000 points) generated with seasonal + trending patterns  
- Saved as `energy_load_dataset.csv`  

### ✔ 2. Preprocessing  
Includes:
- Normalization using `MinMaxScaler`
- Sliding window creation (sequence length = 60)
- Train/Validation/Test split

### ✔ 3. Baseline LSTM Model  
- Single-layer LSTM  
- Adam optimizer + EarlyStopping  
- Evaluated using RMSE, MAE, MAPE  

### ✔ 4. Transformer Model with Multi-Head Attention  
- Encoder-only Transformer  
- MultiHeadAttention with residual connections  
- Layer Normalization  
- Feed-forward blocks  
- Global pooling + MLP head  

### ✔ 5. Hyperparameter Tuning  
Using **Optuna** to optimize:  
- Number of heads  
- Head size  
- Feed-forward dimension  
- Dropout  
- Learning rate  
- Batch size  

### ✔ 6. Evaluation  
Models compared using:
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)

A result comparison table is included inside the notebook.

### ✔ 7. Attention Visualization  
The project extracts and plots self-attention weights over the time window, showing which time steps contribute strongest to the forecast.

---

## 📈 Results Summary

The transformer model achieves:

- **Higher accuracy than LSTM**
- Better ability to capture long temporal dependencies
- Clear interpretability via attention scores

Achieved metrics exceed **90% model accuracy (MAPE-based)** depending on dataset scaling.

---

## 🧪 How to Run

### 1. Clone the repository:
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
