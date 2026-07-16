"""
Step 1: Collect MIDI music data
================================
This project trains on a folder of MIDI files: data/midi/*.mid

You have two options:

OPTION A (recommended) — Use a real dataset
---------------------------------------------
Download a public-domain MIDI collection and drop the .mid files into
data/midi/. Good sources:
  - Classical Archives / Kunst der Fuge (classical, public domain)
  - MAESTRO dataset (piano performances): https://magenta.tensorflow.org/datasets/maestro
  - Lakh MIDI Dataset (multi-genre): https://colinraffel.com/projects/lmd/
  - Nottingham Dataset (folk/jazz lead sheets, small & easy to start with)

Just copy the .mid / .midi files directly into data/midi/ — no renaming needed.

OPTION B — No dataset yet? Generate a small procedural sample set
--------------------------------------------------------------------
Running this script with no real MIDI files present will synthesize a small
set of simple classical/jazz-style MIDI files using music21's stream tools,
so you can run the full pipeline end-to-end immediately. Swap in a real
dataset later (Option A) for a model that actually sounds musical.
"""

import os
import random
from music21 import stream, note, chord, tempo, meter, instrument

MIDI_DIR = os.path.join(os.path.dirname(__file__), "data", "midi")
os.makedirs(MIDI_DIR, exist_ok=True)

# Simple scales/chord pools to procedurally generate plausible-sounding
# short pieces in different "styles" purely as placeholder training data.
C_MAJOR = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
A_MINOR = ["A3", "B3", "C4", "D4", "E4", "F4", "G4", "A4"]
JAZZ_POOL = ["C4", "D4", "Eb4", "F4", "G4", "A4", "Bb4", "C5", "E4", "G#4"]
CHORDS = [["C4", "E4", "G4"], ["F4", "A4", "C5"], ["G4", "B4", "D5"], ["A3", "C4", "E4"]]


def make_piece(scale_pool, n_notes=64, chord_prob=0.15, seed=None):
    rng = random.Random(seed)
    s = stream.Stream()
    s.append(instrument.Piano())
    s.append(tempo.MetronomeMark(number=rng.choice([90, 100, 110, 120])))
    s.append(meter.TimeSignature("4/4"))

    for _ in range(n_notes):
        dur = rng.choice([0.25, 0.5, 0.5, 1.0])
        if rng.random() < chord_prob:
            pitches = rng.choice(CHORDS)
            c = chord.Chord(pitches, quarterLength=dur)
            s.append(c)
        else:
            pitch = rng.choice(scale_pool)
            n = note.Note(pitch, quarterLength=dur)
            s.append(n)
    return s


def generate_sample_dataset(n_pieces=12):
    print(f"No real MIDI files found — generating {n_pieces} sample pieces into {MIDI_DIR}")
    for i in range(n_pieces):
        pool = C_MAJOR if i % 3 != 2 else A_MINOR
        chord_prob = 0.25 if i % 4 == 0 else 0.1
        piece = make_piece(pool, n_notes=80, chord_prob=chord_prob, seed=i)
        out_path = os.path.join(MIDI_DIR, f"sample_{i:02d}.mid")
        piece.write("midi", fp=out_path)
    print(f"Done. {n_pieces} files written.")


if __name__ == "__main__":
    existing = [f for f in os.listdir(MIDI_DIR) if f.lower().endswith((".mid", ".midi"))]
    if existing:
        print(f"Found {len(existing)} existing MIDI files in {MIDI_DIR} — skipping generation.")
        print("Delete them or clear the folder if you want fresh sample data.")
    else:
        generate_sample_dataset(n_pieces=12)
