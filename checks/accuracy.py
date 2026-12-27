"""Prüft das Transkript: Stimmen die Wörter und die Sprecher?

Dafür korrigiert ein Mensch das Transkript, am einfachsten im Browser mit Bericht.html. Was Whisper
verstanden hat, steht weiter in Transkript_Whisper.csv. Links die richtige Fassung, rechts die von Whisper:

    python -m checks.accuracy Ergebnisse/mein_video/Transkript.csv Ergebnisse/mein_video/Transkript_Whisper.csv
"""
import re
import sys
from collections import defaultdict

from steps.analyse import read_transcript


def normalise(text):
    """Groß- und Kleinschreibung und Satzzeichen sollen nicht als Fehler zählen."""
    return re.findall(r"\w+", text.lower())


def word_errors(expected, recognised):
    """Kleinste Zahl an falschen, fehlenden und zusätzlichen Wörtern (Levenshtein-Abstand)."""
    previous = list(range(len(recognised) + 1))
    for i, word in enumerate(expected, start=1):
        current = [i]
        for j, other in enumerate(recognised, start=1):
            current.append(min(previous[j] + 1,                     # Wort fehlt
                               current[j - 1] + 1,                  # Wort zu viel
                               previous[j - 1] + (word != other)))  # Wort falsch oder richtig
        previous = current
    return previous[-1]


def speaker_accuracy(original, transcript):
    """Anteil der Redezeit, der bei der richtigen Person steht.

    Das Programm kennt keine Namen, nur "Sprecher 1". Er wird mit der Person verglichen,
    mit der er sich am längsten überschneidet. Jede Person kommt dabei nur einmal vor.
    """
    shared = defaultdict(float)
    for start, end, person, _ in original:
        for other_start, other_end, speaker, _ in transcript:
            shared[person, speaker] += max(0, min(end, other_end) - max(start, other_start))
    right, persons, speakers = 0, set(), {"Unbekannt"}
    for (person, speaker), seconds in sorted(shared.items(), key=lambda item: item[1], reverse=True):
        if person not in persons and speaker not in speakers:
            right += seconds
            persons.add(person)
            speakers.add(speaker)
    return right / max(1e-9, sum(shared.values()))


def main(original, transcript):
    original, transcript = read_transcript(original), read_transcript(transcript)
    if original == transcript:
        print("Beide Tabellen sind gleich. Zuerst muss ein Mensch das Transkript korrigieren.")
        return
    expected, recognised = (normalise(" ".join(row[3] for row in rows)) for rows in (original, transcript))
    errors = word_errors(expected, recognised)
    rate = f"{errors / len(expected):.1%}".replace(".", ",").replace("%", " %")
    print(f"Wörter:   {errors} Fehler bei {len(expected)} Wörtern, Wortfehlerrate {rate}")
    print(f"Sprecher: {speaker_accuracy(original, transcript) * 100:.0f} % der Redezeit bei der richtigen Person")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
