"""
Step 3: Build and train an LSTM model on the note sequences
==============================================================
A stacked LSTM is a strong, standard choice for symbolic music generation
(used in well-known projects like Google's Magenta and the classic
"Classical-Piano-Composer" LSTM). It learns to predict the next
(pitch/chord, duration) event given the previous SEQUENCE_LENGTH events.

Run 2_preprocess.py first to produce data/processed.pkl.
"""

import os
import pickle
import argparse
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "processed.pkl")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
MODEL_PATH = os.path.join(BASE_DIR, "checkpoints", "music_lstm.keras")
os.makedirs(CKPT_DIR, exist_ok=True)


def build_model(seq_len, n_vocab):
    model = keras.Sequential([
        layers.Input(shape=(seq_len, 1)),
        layers.LSTM(256, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(256, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(256),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_vocab, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def train(epochs=50, batch_size=64):
    with open(DATA_PATH, "rb") as f:
        data = pickle.load(f)

    X, y = data["network_input"], data["network_output"]
    seq_len, n_vocab = data["seq_len"], data["n_vocab"]
    print(f"Training data: {X.shape[0]} sequences, seq_len={seq_len}, vocab={n_vocab}")

    model = build_model(seq_len, n_vocab)
    model.summary()

    checkpoint = keras.callbacks.ModelCheckpoint(
        MODEL_PATH, monitor="loss", save_best_only=True, verbose=1
    )
    early_stop = keras.callbacks.EarlyStopping(monitor="loss", patience=8, restore_best_weights=True)

    model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[checkpoint, early_stop],
    )

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size)
