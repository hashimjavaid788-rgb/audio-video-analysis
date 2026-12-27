"""Liest und schreibt die CSV-Tabellen. Alle Schritte benutzen dasselbe Format.

Getrennt wird mit Semikolon, Kommazahlen haben ein Komma. Aus "2.11" würde ein deutsches
Excel sonst den 2. November machen.
"""
import csv
import io
from pathlib import Path


def write_table(path, header, rows):
    # utf-8-sig, damit Excel Umlaute richtig anzeigt
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f, delimiter=";")
        out.writerow(header)
        for row in rows:
            out.writerow([str(v).replace(".", ",") if isinstance(v, float) else v for v in row])
    return Path(path)


def read_table(path, needed):
    """Gibt jede Zeile als dict zurück. needed: Spalten, die es geben muss."""
    data = Path(path).read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")  # so speichert Excel, wenn man nur "CSV" auswählt
    # Excel nimmt je nach Sprache Semikolon oder Komma.
    delimiter = ";" if ";" in text.split("\n")[0] else ","
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    missing = [name for name in needed if name not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"{Path(path).name}: Spalte fehlt: {', '.join(missing)}")
    return list(reader)


def number(text):
    return float(text.replace(",", "."))
