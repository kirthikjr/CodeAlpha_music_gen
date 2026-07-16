"""
Step 4: Generate new music and save it as a MIDI file
=========================================================
Loads the trained LSTM, seeds it with a random sequence from the training
data, then autoregressively samples new events one at a time (feeding each
prediction back in as input for the next step). Decodes the generated
integer sequence back into music21 Note/Chord objects using each event's
"pitch:duration" encoding, and writes the result to output/generated.mid.

Temperature controls randomness: lower = safer/more repetitive,
higher = more adventurous/chaotic.
"""

import os
import pickle
import argparse
import numpy as np
from tensorflow import keras
from music21 import stream, note, chord, instrument, tempo

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "processed.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "checkpoints", "music_lstm.keras")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)


def sample_with_temperature(probs, temperature=1.0):
    probs = np.asarray(probs).astype("float64")
    if temperature <= 0:
        return int(np.argmax(probs))
    probs = np.log(probs + 1e-9) / temperature
    probs = np.exp(probs)
    probs = probs / np.sum(probs)
    return int(np.random.choice(len(probs), p=probs))


def generate_sequence(model, data, n_events=200, temperature=1.0, seed=None):
    rng = np.random.default_rng(seed)
    seq_len, n_vocab = data["seq_len"], data["n_vocab"]
    int_to_note = data["int_to_note"]

    start_idx = int(rng.integers(0, len(data["network_input"])))
    pattern = list((data["network_input"][start_idx] * n_vocab).astype(int).flatten())

    generated_ints = []
    for _ in range(n_events):
        model_input = np.reshape(pattern, (1, seq_len, 1)) / float(n_vocab)
        probs = model.predict(model_input, verbose=0)[0]
        next_idx = sample_with_temperature(probs, temperature)
        generated_ints.append(next_idx)
        pattern.append(next_idx)
        pattern = pattern[1:]

    return [int_to_note[i] for i in generated_ints]


def events_to_midi(events, out_path, bpm=110):
    s = stream.Stream()
    s.append(instrument.Piano())
    s.append(tempo.MetronomeMark(number=bpm))

    for ev in events:
        pitch_part, dur_part = ev.rsplit(":", 1)
        dur = float(dur_part)
        if pitch_part == "REST":
            s.append(note.Rest(quarterLength=dur))
        elif "." in pitch_part:
            pitches = pitch_part.split(".")
            s.append(chord.Chord(pitches, quarterLength=dur))
        else:
            s.append(note.Note(pitch_part, quarterLength=dur))

    s.write("midi", fp=out_path)
    print(f"Saved generated MIDI to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_events", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--out", type=str, default=os.path.join(OUT_DIR, "generated.mid"))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    with open(DATA_PATH, "rb") as f:
        data = pickle.load(f)

    model = keras.models.load_model(MODEL_PATH)
    events = generate_sequence(model, data, n_events=args.n_events,
                                temperature=args.temperature, seed=args.seed)
    events_to_midi(events, args.out)
