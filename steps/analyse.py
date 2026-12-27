"""Transkript lesen und Redezeit, Pausen und Sprechtempo berechnen.

Alle Zeiten sind in Sekunden.
"""
import math
import re

from steps.tables import number, read_table

FIELDS = ["Start", "Ende", "Sprecher", "Text"]
MIN_PAUSE = 0.5  # kürzere Lücken zählen nicht als Pause


def read_transcript(file):
    """Liest das Transkript und gibt sortierte Zeilen (start, ende, sprecher, text) zurück."""
    rows = []
    for line, row in enumerate(read_table(file, FIELDS), start=2):
        try:
            start, end = number(row["Start"]), number(row["Ende"])
        except (ValueError, AttributeError):
            raise ValueError(f"Zeile {line}: Start oder Ende ist keine Zahl")
        text = (row["Text"] or "").strip()
        if not 0 <= start < end < math.inf or not text:
            raise ValueError(f"Zeile {line}: Zeiten oder Text prüfen")
        rows.append((start, end, (row["Sprecher"] or "").strip() or "Unbekannt", text))
    if not rows:
        raise ValueError("Das Transkript ist leer")
    return sorted(rows)


def intervals(rows, min_pause=MIN_PAUSE):
    """Berechnet die gesamte Sprechzeit und alle Pausen.

    Reden zwei Leute gleichzeitig, zählt diese Zeit nur einmal. Deshalb merkt sich
    die Schleife in `end`, bis wohin schon gesprochen wurde.
    """
    end = rows[0][0]
    speech = 0
    pauses = []
    for start, stop, *_ in rows:
        # 1e-8 fängt Rundungsfehler bei Kommazahlen ab
        if start - end >= min_pause - 1e-8:
            pauses.append((end, start, start - end))
        speech += max(0, stop - max(end, start))
        end = max(end, stop)
    return speech, pauses


def count_words(text):
    """Zählt Wörter. "Lern-App" und "geht's" zählen als ein Wort."""
    return len(re.findall(r"\w+(?:[-’']\w+)*", text))


def speaker_stats(rows):
    """Gibt pro Sprecher (name, redezeit, wörter, wörter pro minute) zurück."""
    stats = []
    for name in sorted({row[2] for row in rows}):
        own = [row for row in rows if row[2] == name]
        seconds, _ = intervals(own)
        words = sum(count_words(row[3]) for row in own)
        stats.append((name, seconds, words, words * 60 / seconds))
    return stats
