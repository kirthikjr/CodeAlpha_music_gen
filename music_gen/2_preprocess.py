"""
Step 2: Preprocess MIDI files into note sequences
====================================================
Parses every MIDI file in data/midi/ with music21, extracting a flat
sequence of "events" per file (notes as pitch names, chords as
dot-joined pitch strings, e.g. "C4" or "C4.E4.G4"). Also records each
event's duration (quarterLength) as a paired sequence.

Builds a vocabulary over all observed (pitch, duration) events, encodes
every piece as an integer sequence, then slices those sequences into
fixed-length (input_sequence -> next_event) training pairs — the
standard setup for next-token prediction with an LSTM.

Output: data/processed.pkl containing:
    - network_input   : (n_samples, seq_len, 1) normalized ints, model input
    - network_output   : (n_samples, n_vocab) one-hot, model target
    - vocab            : sorted list of unique "pitch:duration" event strings
    - note_to_int / int_to_note : lookup dicts
    - seq_len
"""

import os
import glob
import pickle
import numpy as np
from music21 import converter, note, chord

BASE_DIR = os.path.dirname(__file__)
MIDI_DIR = os.path.join(BASE_DIR, "data", "midi")
OUT_PATH = os.path.join(BASE_DIR, "data", "processed.pkl")

SEQUENCE_LENGTH = 32  # how many previous events the model sees to predict the next one


def extract_events(midi_path):
    """Parse one MIDI file into a list of 'pitch:duration' event strings."""
    events = []
    try:
        midi = converter.parse(midi_path)
    except Exception as e:
        print(f"  ! skipping {os.path.basename(midi_path)}: {e}")
        return events

    parts = midi.flatten().notesAndRests

    for element in parts:
        dur = round(float(element.quarterLength), 2)
        if isinstance(element, note.Note):
            events.append(f"{element.nameWithOctave}:{dur}")
        elif isinstance(element, chord.Chord):
            pitches = ".".join(p.nameWithOctave for p in element.pitches)
            events.append(f"{pitches}:{dur}")
        elif isinstance(element, note.Rest):
            events.append(f"REST:{dur}")
    return events


def build_dataset():
    midi_files = sorted(glob.glob(os.path.join(MIDI_DIR, "*.mid")) +
                         glob.glob(os.path.join(MIDI_DIR, "*.midi")))
    if not midi_files:
        raise SystemExit(f"No MIDI files found in {MIDI_DIR}. Run 1_prepare_data.py first.")

    print(f"Found {len(midi_files)} MIDI files. Parsing with music21...")
    all_piece_events = []
    for path in midi_files:
        events = extract_events(path)
        if len(events) > SEQUENCE_LENGTH:
            all_piece_events.append(events)
            print(f"  parsed {os.path.basename(path)}: {len(events)} events")

    if not all_piece_events:
        raise SystemExit("No piece had enough events to train on. Add more/longer MIDI files.")

    # Build vocabulary over every event seen across every piece
    vocab = sorted({ev for events in all_piece_events for ev in events})
    note_to_int = {ev: i for i, ev in enumerate(vocab)}
    int_to_note = {i: ev for ev, i in note_to_int.items()}
    n_vocab = len(vocab)
    print(f"Vocabulary size: {n_vocab} unique (pitch/chord, duration) events")

    # Slice each piece into (sequence_in -> next_event) training pairs
    network_input, network_output = [], []
    for events in all_piece_events:
        encoded = [note_to_int[e] for e in events]
        for i in range(len(encoded) - SEQUENCE_LENGTH):
            seq_in = encoded[i:i + SEQUENCE_LENGTH]
            seq_out = encoded[i + SEQUENCE_LENGTH]
            network_input.append(seq_in)
            network_output.append(seq_out)

    n_patterns = len(network_input)
    print(f"Total training sequences: {n_patterns}")

    X = np.reshape(network_input, (n_patterns, SEQUENCE_LENGTH, 1)).astype(np.float32)
    X = X / float(n_vocab)  # normalize for LSTM stability

    y = np.zeros((n_patterns, n_vocab), dtype=np.float32)
    for i, out_idx in enumerate(network_output):
        y[i, out_idx] = 1.0

    with open(OUT_PATH, "wb") as f:
        pickle.dump({
            "network_input": X,
            "network_output": y,
            "vocab": vocab,
            "note_to_int": note_to_int,
            "int_to_note": int_to_note,
            "seq_len": SEQUENCE_LENGTH,
            "n_vocab": n_vocab,
        }, f)

    print(f"Saved preprocessed dataset to {OUT_PATH}")
    return X, y, vocab


if __name__ == "__main__":
    build_dataset()
