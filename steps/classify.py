"""Schritt 3 (optional): Ein Sprachmodell ordnet jede Zeile einer Kategorie zu.

Das Modell läuft mit Ollama (https://ollama.com) auf dem eigenen Rechner.
Die Kategorien stehen in kategorien.csv und lassen sich dort ändern.
"""
import json
import urllib.error
import urllib.request
from pathlib import Path

from steps.analyse import FIELDS, read_transcript
from steps.tables import read_table, write_table

OLLAMA = "http://localhost:11434/api/chat"
CATEGORIES = Path(__file__).parent.parent / "kategorien.csv"
CONTEXT = 3  # so viele Zeilen davor sieht das Modell. "Ja, genau" ist allein kaum einzuordnen.


def read_categories(file=CATEGORIES):
    return {row["Kategorie"]: row["Beschreibung"] for row in read_table(file, ["Kategorie", "Beschreibung"])}


def write_labels(path, rows, labels):
    return write_table(path, FIELDS + ["Kategorie"], ([*row, label] for row, label in zip(rows, labels)))


def write_template(transcript, folder):
    """Legt eine Tabelle mit leerer Spalte "Kategorie" an, die ein Mensch ausfüllt."""
    path = Path(folder) / "Kategorien_Mensch.csv"
    if not path.exists():  # schon ausgefüllte Tabellen nicht überschreiben
        rows = read_transcript(transcript)
        write_labels(path, rows, [""] * len(rows))
    return path


def build_prompt(rows, i, categories):
    names = "\n".join(f"- {name}: {text}" for name, text in categories.items())
    before = "\n".join(f"{row[2]}: {row[3]}" for row in rows[max(0, i - CONTEXT):i]) or "(Anfang)"
    return (f"Ordne eine Äußerung aus einem Gespräch genau einer Kategorie zu.\n\n"
            f"Kategorien:\n{names}\n\n"
            f"Was vorher gesagt wurde:\n{before}\n\n"
            f"Diese Äußerung einordnen:\n{rows[i][2]}: {rows[i][3]}\n\n"
            f'Antworte als JSON mit dem Feld "Kategorie".')


def ask(prompt, names, model):
    """Fragt das Modell. Das Schema lässt als Antwort nur die vorgegebenen Kategorien zu."""
    question = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "format": {
            "type": "object",
            "properties": {"Kategorie": {"type": "string", "enum": names}},
            "required": ["Kategorie"],
        },
        "options": {"temperature": 0, "seed": 1},  # gleiche Frage, möglichst gleiche Antwort
        "think": False,
        "stream": False,
    }
    request = urllib.request.Request(OLLAMA, json.dumps(question).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            answer = json.load(response)["message"]["content"]
    except urllib.error.HTTPError as error:
        raise RuntimeError("Ollama meldet einen Fehler: " + error.read().decode())
    except urllib.error.URLError:
        raise RuntimeError("Ollama ist nicht erreichbar. Läuft das Programm?")
    return json.loads(answer)["Kategorie"]


def classify(transcript, folder, model, categories_file=CATEGORIES):
    """Schreibt Kategorien_Modell.csv mit einer Kategorie pro Zeile."""
    rows = read_transcript(transcript)
    categories = read_categories(categories_file)
    labels = [ask(build_prompt(rows, i, categories), list(categories), model) for i in range(len(rows))]
    return write_labels(Path(folder) / "Kategorien_Modell.csv", rows, labels)
