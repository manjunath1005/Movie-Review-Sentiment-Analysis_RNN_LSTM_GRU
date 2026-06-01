# 🎬 Movie Review Sentiment Analysis System

## 📌 Project Overview

This project is a Deep Learning based Movie Review Sentiment Analysis System that classifies movie reviews as **Positive** or **Negative**.

The system compares the performance of three popular Recurrent Neural Network architectures:

* SimpleRNN
* LSTM (Long Short-Term Memory)
* GRU (Gated Recurrent Unit)

The best-performing model is deployed using **Streamlit** for real-time sentiment prediction.

---

## 🚀 Features

### Dataset Analysis

* Total Reviews
* Positive Reviews Count
* Negative Reviews Count
* Average Review Length
* Longest Review
* Shortest Review

### Text Preprocessing

* Lowercase Conversion
* Tokenization
* Sequence Generation
* Padding

### Deep Learning Models

* SimpleRNN
* LSTM
* GRU

### Performance Comparison

* Accuracy
* Precision
* Recall
* F1 Score
* Validation Accuracy
* Validation Loss
* Number of Parameters

### Interactive Streamlit Dashboard

* Review Sentiment Prediction
* Confidence Score
* Positive vs Negative Probability Visualization
* Model Selection
* Model Comparison Dashboard

---

## 📊 Model Performance

| Model     | Accuracy (%) |
| --------- | ------------ |
| SimpleRNN | 50.83        |
| LSTM      | 69.79        |
| GRU       | 82.18        |

🏆 **Best Performing Model: GRU**

---

## 🧠 Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Pandas
* Scikit-learn
* Plotly
* Streamlit

---

## 📂 Project Structure

```text
Movie-Review-Sentiment-Analysis_RNN_LSTM_GRU/
│
├── app.py
├── simple_rnn_model.h5
├── lstm_model.h5
├── gru_model.h5
├── requirements.txt
├── README.md
└── notebook.ipynb
```

---

## 📈 Example Reviews

### Positive Review

```text
This movie was absolutely fantastic. The acting was excellent, the story was engaging, and the visuals were stunning. I enjoyed every minute of it.
```

### Negative Review

```text
This movie was terrible. The acting was poor, the story was boring, and it felt like a complete waste of time.
```

---

## 📋 Project Objectives

* Build a complete NLP sentiment analysis pipeline.
* Compare SimpleRNN, LSTM, and GRU architectures.
* Evaluate model performance using multiple metrics.
* Deploy the best model using Streamlit.
* Enable real-time sentiment prediction.

---

## 🎯 Conclusion

The GRU model achieved the highest performance with an accuracy of **82.18%**, outperforming both SimpleRNN and LSTM. The deployed Streamlit application provides an intuitive interface for real-time movie review sentiment classification and model comparison.
