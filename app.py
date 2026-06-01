import streamlit as st
import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pandas as pd


st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.title {
    text-align:center;
    font-size:48px;
    font-weight:bold;
    color:#1e3a8a;
}

.subtitle {
    text-align:center;
    font-size:22px;
    color:#64748b;
    margin-bottom:30px;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: white;
    border-radius: 15px;
    padding: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
}

.stDataFrame {
    border-radius:15px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    layout="wide"
)

# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------
MAX_SEQUENCE_LENGTH = 256
EMBEDDING_DIM = 16
RNN_UNITS = 32
APP_DIR = Path(__file__).resolve().parent

# --------------------------------------------------
# LOAD WORD INDEX
# --------------------------------------------------
word_index = imdb.get_word_index()

# Reverse mapping
reverse_word_index = {
    value + 3: key
    for key, value in word_index.items()
}

reverse_word_index[0] = "<PAD>"
reverse_word_index[1] = "<START>"
reverse_word_index[2] = "<UNK>"
reverse_word_index[3] = "<UNUSED>"

VOCAB_SIZE = len(word_index) + 1

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------
def _build_simple_rnn():
    return tf.keras.Sequential(
        [
            tf.keras.layers.Embedding(VOCAB_SIZE, EMBEDDING_DIM),
            tf.keras.layers.SimpleRNN(RNN_UNITS),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )


def _build_lstm():
    return tf.keras.Sequential(
        [
            tf.keras.layers.Embedding(VOCAB_SIZE, EMBEDDING_DIM),
            tf.keras.layers.LSTM(RNN_UNITS),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )


def _build_gru():
    return tf.keras.Sequential(
        [
            tf.keras.layers.Embedding(VOCAB_SIZE, EMBEDDING_DIM),
            tf.keras.layers.GRU(RNN_UNITS),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )


def _load_sentiment_model(path, builder):
    path = str(path)
    try:
        return tf.keras.models.load_model(path)
    except (TypeError, ValueError):
        model = builder()
        model.build((None, MAX_SEQUENCE_LENGTH))
        model.load_weights(path)
        return model


@st.cache_resource
def load_models():
    simple_rnn = _load_sentiment_model(
        APP_DIR / "simple_rnn_model.h5", _build_simple_rnn
    )
    lstm = _load_sentiment_model(APP_DIR / "lstm_model.h5", _build_lstm)
    gru = _load_sentiment_model(APP_DIR / "gru_model.h5", _build_gru)

    return simple_rnn, lstm, gru

simple_rnn_model, lstm_model, gru_model = load_models()

# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------
def text_to_sequence(text):

    words = text.lower().split()

    sequence = []

    for word in words:
        idx = word_index.get(word, 2)
        sequence.append(idx + 3)

    padded = pad_sequences(
        [sequence],
        maxlen=MAX_SEQUENCE_LENGTH,
        padding="post",
        truncating="post"
    )

    return padded


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------
def predict_sentiment(model, review):

    sequence = text_to_sequence(review)

    prob = float(model.predict(sequence, verbose=0)[0][0])

    sentiment = "Positive" if prob >= 0.5 else "Negative"

    confidence = prob if prob >= 0.5 else (1 - prob)

    return sentiment, confidence, prob


# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("🎬 Movie Review Sentiment Analysis System")
st.subheader("Deep Learning Based Sentiment Classification")
st.markdown("---")

st.markdown("## Model Performance")

performance_df = pd.DataFrame({
    "Model": ["SimpleRNN", "LSTM", "GRU"],
    "Accuracy (%)": [50.83, 69.79, 82.18]
})

st.dataframe(performance_df, use_container_width=True)


# --------------------------------------------------
# MODEL SELECTION
# --------------------------------------------------
selected_model = st.selectbox(
    "Select Model",
    ["GRU", "LSTM", "SimpleRNN"]
)
review = st.text_area(
    "Enter your movie review here...",
    height=180
)

# --------------------------------------------------
# ANALYZE BUTTON
# --------------------------------------------------
if st.button("Analyze Review"):

    if review.strip() == "":
        st.warning("Please enter a review.")
        st.stop()

    if selected_model == "SimpleRNN":
        model = simple_rnn_model

    elif selected_model == "LSTM":
        model = lstm_model

    else:
        model = gru_model

    sentiment, confidence, prob = predict_sentiment(
        model,
        review
    )

    # ----------------------------------------------
    # OUTPUT AREA
    # ----------------------------------------------
    st.markdown("## Prediction Result")

    if sentiment == "Positive":
        st.markdown(
            "<h2 style='color:green;'>😊 Positive Review</h2>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<h2 style='color:red;'>😞 Negative Review</h2>",
            unsafe_allow_html=True
        )

    st.info(
        f"Confidence: {confidence * 100:.2f}%"
    )

    # ----------------------------------------------
    # PROBABILITIES
    # ----------------------------------------------
    positive_prob = prob * 100
    negative_prob = (1 - prob) * 100

    st.markdown("## Probability Distribution")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Positive Probability",
            f"{positive_prob:.2f}%"
        )

    with col2:
        st.metric(
            "Negative Probability",
            f"{negative_prob:.2f}%"
        )

    chart_df = pd.DataFrame(
        {
            "Probability": [
                positive_prob,
                negative_prob
            ]
        },
        index=["Positive", "Negative"]
    )

    import plotly.graph_objects as go

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence*100,
        title={'text': "Confidence"},
        gauge={'axis': {'range': [0, 100]}}
    ))

    st.plotly_chart(gauge, use_container_width=True)

    # ----------------------------------------------
    # COMPARE ALL MODELS
    # ----------------------------------------------
    st.markdown("---")
    st.markdown("## Model Comparison")

    sr_sent, sr_conf, sr_prob = predict_sentiment(
        simple_rnn_model,
        review
    )

    lstm_sent, lstm_conf, lstm_prob = predict_sentiment(
        lstm_model,
        review
    )

    gru_sent, gru_conf, gru_prob = predict_sentiment(
        gru_model,
        review
    )

    comparison = pd.DataFrame(
        {
            "Model": [
                "SimpleRNN",
                "LSTM",
                "GRU"
            ],
            "Sentiment": [
                sr_sent,
                lstm_sent,
                gru_sent
            ],
            "Confidence (%)": [
                round(sr_conf * 100, 2),
                round(lstm_conf * 100, 2),
                round(gru_conf * 100, 2)
            ]
        }
    )

    st.dataframe(
        comparison,
        use_container_width=True
    )
