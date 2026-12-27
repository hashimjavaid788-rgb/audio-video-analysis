"""Experiment: Hilft es, leise Stellen lauter zu machen, bevor Whisper zuhört?

    python -m experiment.volume

Aus den beiden Beispielen entsteht zusätzlich eine schwierige Fassung, die mehr nach Klassenzimmer
klingt: Alle außer der Lehrkraft sind 14 dB leiser, dazu kommen Hall und Rauschen.

Whisper antwortet schon bei winzigen Änderungen etwas anders. Ein einzelner Durchlauf beweist
deshalb wenig. Jede Aufnahme wird fünfmal transkribiert, jedes Mal um 0,13 s verschoben.
"""
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

from checks.accuracy import normalise, word_errors
from steps.analyse import read_transcript
from steps.transcribe import extract, load_samples, recognise

RATE = 16000


def make_difficult(samples, rows):
    """Leisere Stimmen, Hall und Rauschen. Mit festem Startwert, damit immer dasselbe herauskommt."""
    random = np.random.default_rng(0)
    quiet = samples.copy()
    for start, end, speaker, _ in rows:
        if speaker != "Lehrkraft":
            quiet[int(start * RATE):int(end * RATE)] *= 10 ** (-14 / 20)
    length = int(0.35 * RATE)
    echo = random.normal(size=length) * np.exp(-np.arange(length) / (0.09 * RATE)) * 0.05
    echo[0] = 1  # der direkte Schall
    noise = np.convolve(random.normal(size=len(samples)), 0.93 ** np.arange(100))[:len(samples)]
    return np.convolve(quiet, echo)[:len(samples)] * 0.35 + noise / noise.std() * 0.0035


def count_errors(samples, expected, even_out, model):
    with tempfile.TemporaryDirectory() as folder:
        raw, ready = Path(folder) / "roh.wav", Path(folder) / "fertig.wav"
        with wave.open(str(raw), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        extract(raw, ready, even_out)
        words = recognise(load_samples(ready), model, "de", "cpu")
    return word_errors(expected, normalise("".join(word for _, _, word in words)))


def main(model="turbo", rounds=5):
    for name, file in (("Unterricht", "Unterricht.mp4"), ("Gespraech", "Gespraech.mp3")):
        rows = read_transcript(f"beispiel/{name}_Original.csv")
        expected = normalise(" ".join(row[3] for row in rows))
        with tempfile.TemporaryDirectory() as folder:
            extract(f"beispiel/{file}", Path(folder) / "a.wav", even_out=False)
            samples = load_samples(Path(folder) / "a.wav")
        for version, sound in (("wie aufgenommen", samples), ("schwierig", make_difficult(samples, rows))):
            for even_out in (False, True):
                errors = [count_errors(np.concatenate([np.zeros(int(i * 0.13 * RATE)), sound]), expected, even_out, model)
                          for i in range(int(rounds))]
                print(f"{name:10} {version:16} {'mit' if even_out else 'ohne':5} Ausgleich: "
                      f"{np.mean(errors) / len(expected):6.1%} falsche Wörter, einzeln {errors}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
