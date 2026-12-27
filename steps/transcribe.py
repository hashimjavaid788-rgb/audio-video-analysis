"""Schritt 1: Ton aus einer Aufnahme holen und mit Whisper in Text umwandeln.

Alles läuft auf dem eigenen Rechner. Nur das Sprachmodell wird beim ersten Mal
aus dem Internet geladen.
"""
import os
import re
import shutil
import subprocess
import tempfile
import wave
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from steps.analyse import FIELDS
from steps.speakers import detect_turns
from steps.tables import write_table

# Beim Herunterladen der Modelle erscheinen unter Windows sonst lange rote Hinweise, die nichts bedeuten.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

RATE = 16000        # so viele Messwerte pro Sekunde erwartet Whisper
MAX_GAP = 0.5       # ab dieser Lücke beginnt eine neue Zeile
MAX_LENGTH = 10     # längste Zeile im Transkript
MAX_SHIFT = 1.5     # so viele Sekunden darf der Anfang einer Zeile höchstens wandern

# Macht leise Stellen lauter. Wer weit weg vom Mikrofon sitzt, ist sonst kaum zu verstehen.
# Was das bringt, misst experiment/volume.py.
EVEN_OUT = "dynaudnorm=f=300:g=11:p=0.9:m=20"

# Nach Beispielsätzen setzt Whisper öfter Punkte und Fragezeichen. Das hilft nur den großen Modellen,
# "small" lässt damit mehr Wörter weg. Versteht Whisper nichts, schreibt es manchmal diese Sätze ab.
# Deshalb handeln sie von etwas, das im Unterricht kaum vorkommt, und werden danach aussortiert.
EXAMPLE = "Wann fährt der Zug nach Bremen? Er fährt um acht Uhr. Haben Sie eine Fahrkarte?"

# Ist Whisper unsicher, versucht es dieselbe Stelle noch einmal und würfelt dabei immer stärker. In der
# letzten Stufe kommen erfundene Sätze heraus. Dann steht im Transkript lieber "(unverständlich)".
GUESSES = [0, 0.2, 0.4, 0.6]
UNCLEAR = "(unverständlich)"

# int8 rechnet mit gröberen Zahlen. Das spart Speicher und ist auf dem Prozessor schneller.
COMPUTE_TYPE = {"cpu": "int8", "cuda": "float16"}


def extract(video, wav, even_out=True):
    """Speichert die erste Tonspur als WAV: ein Kanal, 16 kHz. Dieses Format erwartet Whisper.

    Beginnt der Ton später als das Bild oder fehlen Stücke, füllt aresample sie mit Stille.
    Sonst laufen Ton und Bild auseinander, und die Wartezeiten stimmen nicht mehr.
    """
    filters = "aresample=async=1:first_pts=0" + ("," + EVEN_OUT if even_out else "")
    if not Path(video).is_file():
        raise FileNotFoundError(f"Aufnahme nicht gefunden: {video}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(video), "-map", "0:a:0",
               "-af", filters, "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(wav)]
    result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise ValueError("Tonspur konnte nicht gelesen werden: " + result.stderr.strip())


def find_speaker(start, end, turns):
    """Sucht, wer während eines Worts am längsten geredet hat.

    Wörter und Sprecher kommen von zwei Modellen, die sich bei den Grenzen nicht ganz einig
    sind. Passt nichts genau, sucht die zweite Runde deshalb bis zu 1 s daneben. Reden zwei
    Leute etwa gleich lang, bleibt es bei "Unbekannt".
    """
    for slack in (0.25, 1):
        overlap = defaultdict(float)
        for turn_start, turn_end, name in turns:
            shared = min(end + slack, turn_end) - max(start - slack, turn_start)
            if shared > 0:
                overlap[name] += shared
        if overlap:
            (name, best), *others = sorted(overlap.items(), key=lambda item: item[1], reverse=True)
            return name if not others or best >= others[0][1] * 2 else "Unbekannt"
    voices = {name for _, _, name in turns}
    return voices.pop() if len(voices) == 1 else "Unbekannt"  # bei nur einer Stimme ist es klar


def join_single_words(speakers):
    """Ein einzelnes Wort mitten im Satz gehört zu der Person, die den Rest des Satzes sagt.

    Bei so kurzen Stücken liegt die Sprechererkennung oft daneben.
    """
    main, count = Counter(speakers).most_common(1)[0]
    if main == "Unbekannt" or count == 1:
        return speakers
    runs = [(name, len(list(group))) for name, group in groupby(speakers)]
    return [main if length == 1 else name for name, length in runs for _ in range(length)]


def voice_start(start, end, speaker, turns):
    """Ab wann in dieser Zeile wirklich die Stimme der Person zu hören ist.

    Whisper lässt das erste Wort oft zu früh anfangen, manchmal schon während jemand anderes redet.
    """
    starts = [turn[0] for turn in turns if turn[2] == speaker and turn[0] < end - 0.1 and turn[1] > start]
    first = min(starts, default=start)
    return round(first, 2) if start < first <= start + MAX_SHIFT else start


def assign(words, turns):
    """Fasst einzelne Wörter zu Zeilen (start, ende, sprecher, text) zusammen.

    Eine neue Zeile beginnt nach einem Satz, nach einer Pause oder wenn jemand anderes redet.
    """
    sentences = []
    for start, end, word in words:
        if not word.strip():
            continue
        # Whisper gibt manchen Wörtern die Länge 0. Weglassen darf man sie trotzdem nicht.
        end = round(max(end, start + 0.1), 2)
        last = sentences[-1][-1] if sentences else None
        if (last and not last[2].endswith((".", "?", "!")) and start - last[1] < MAX_GAP
                and UNCLEAR not in (word, last[2])):
            sentences[-1].append((start, end, word))
        else:
            sentences.append([(start, end, word)])

    rows = []
    for sentence in sentences:
        speakers = join_single_words([find_speaker(start, end, turns) for start, end, _ in sentence])
        for speaker, group in groupby(zip(speakers, sentence), key=lambda pair: pair[0]):
            for part in split_long([word for _, word in group]):
                start, end = part[0][0], max(word[1] for word in part)
                rows.append((voice_start(start, end, speaker, turns), end, speaker,
                             "".join(word[2] for word in part).strip()))
    return rows


def split_long(line):
    """Teilt eine zu lange Zeile an dem Komma, das der Mitte am nächsten ist."""
    start, end = line[0][0], line[-1][1]
    if end - start <= MAX_LENGTH or len(line) < 2:
        return [line]
    places = [i for i in range(1, len(line)) if line[i - 1][2].endswith(",")] or range(1, len(line))
    middle = min(places, key=lambda i: abs(line[i][0] - (start + end) / 2))
    return split_long(line[:middle]) + split_long(line[middle:])


def load_samples(wav):
    """Liest die WAV-Datei als Zahlenreihe zwischen -1 und 1.

    faster-whisper könnte die Datei auch selbst öffnen. Version 1.2.1 stürzt dabei aber
    mit PyAV ab Version 19 ab, deshalb bekommt das Modell hier direkt die Zahlen.
    """
    import numpy as np
    with wave.open(str(wav), "rb") as stream:
        raw = stream.readframes(stream.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype("float32") / 32768


def is_invented(text):
    """Sätze, die Whisper ohne verständliche Sprache schreibt: das Beispiel von oben oder den Abspann
    aus Fernsehuntertiteln, mit denen es gelernt hat ("Untertitelung des ZDF für funk, 2017")."""
    return bool(re.match("Untertitel(ung)? (des ZDF|im Auftrag des|der Amara|von )", text)
                or text in re.split(r"(?<=[.?])\s", EXAMPLE))


def keep_heard(segments):
    """Macht aus den Sätzen von Whisper einzelne Wörter. Erfundenes wird zu "(unverständlich)"."""
    words = []
    for segment in segments:
        if segment.temperature < GUESSES[-1] and not is_invented(segment.text.strip()):
            words += [(round(float(w.start), 2), round(float(w.end), 2), w.word) for w in segment.words or []]
            continue
        start, end = round(float(segment.start), 2), round(float(segment.end), 2)
        if words and words[-1][2] == UNCLEAR and start - words[-1][1] < MAX_GAP:
            start = words.pop()[0]
        words.append((start, end, UNCLEAR))
    return words


def is_downloaded(model):
    from faster_whisper.utils import download_model
    try:
        return Path(model).is_dir() or (Path(download_model(model, local_files_only=True)) / "model.bin").exists()
    except Exception:  # je nach Version heißt der Fehler anders
        return False


def recognise(samples, model, language, device):
    """Whisper gibt zu jedem Wort Start und Ende zurück. vad_filter überspringt Stille."""
    import ctranslate2
    from faster_whisper import WhisperModel
    if not is_downloaded(model):
        print(f"    Das Sprachmodell {model} wird heruntergeladen. Das kann je nach Internet lange dauern, "
              "ist aber nur einmal nötig.", flush=True)
    # Mit festem Startwert kommt auf demselben Rechner jedes Mal dasselbe heraus.
    ctranslate2.set_random_seed(0)
    # Von allein benutzt faster-whisper höchstens 4 Kerne (0). os.cpu_count() zählt jeden Kern doppelt.
    cores = (os.cpu_count() or 0) // 2
    engine = WhisperModel(model, device=device, compute_type=COMPUTE_TYPE[device],
                          cpu_threads=cores if cores > 4 else 0)
    large = any(name in str(model) for name in ("turbo", "large"))

    segments, _ = engine.transcribe(samples, language=language, word_timestamps=True, vad_filter=True,
                                    temperature=GUESSES,
                                    initial_prompt=EXAMPLE if large and language == "de" else None)
    return keep_heard(segments)


def transcribe(recording, folder, model="turbo", language="de", device="cpu", speakers=True, people=None):
    """Erstellt aus einer Aufnahme die Datei Transkript.csv im angegebenen Ordner.

    language: "de", "en" und so weiter. Mit None erkennt Whisper die Sprache selbst.
    device: "cpu" für einen normalen Laptop, "cuda" für eine NVIDIA-Grafikkarte.

    Transkript.csv darf man korrigieren. In Transkript_Whisper.csv bleibt stehen, was Whisper verstanden
    hat. So lässt sich später zählen, wie viele Fehler drin waren.
    """
    folder = Path(folder)
    file = folder / "Transkript.csv"
    if file.exists():
        raise FileExistsError("Transkript existiert schon. Bitte einen neuen Ordner angeben.")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        extract(recording, wav)
        samples = load_samples(wav)
    words = recognise(samples, model, language, device)
    if not words:
        raise ValueError("Keine Sprache erkannt. Tonspur und Sprache prüfen.")
    folder.mkdir(parents=True, exist_ok=True)
    turns = detect_turns(samples, people) if speakers else []
    rows = assign(words, turns)
    unclear = sum(text == UNCLEAR for *_, text in rows)
    if unclear:
        print(f"    {unclear}-mal nicht verstanden. Diese Stellen im Browser anhören und ergänzen.")
    write_table(folder / "Transkript_Whisper.csv", FIELDS, rows)
    return write_table(file, FIELDS, rows)
