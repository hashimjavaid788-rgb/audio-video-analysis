"""Prüft, wie gut die Kategorien des Sprachmodells zu denen eines Menschen passen.

    python -m checks.agreement Ergebnisse/Stunde01/Kategorien_Mensch.csv Ergebnisse/Stunde01/Kategorien_Modell.csv

Es geht auch mit zwei Menschen, die dieselbe Aufnahme eingeordnet haben.
"""
import sys

from steps.tables import read_table


def read_labels(file):
    rows = read_table(file, ["Text", "Kategorie"])
    for line, row in enumerate(rows, start=2):
        if not (row["Kategorie"] or "").strip():
            raise ValueError(f"{file}, Zeile {line}: Kategorie fehlt")
    return [(row["Text"], row["Kategorie"].strip().capitalize()) for row in rows]


def cohens_kappa(first, second):
    """Übereinstimmung ohne den Teil, der schon durch Zufall zu erwarten ist.

    1 heißt immer gleich, 0 heißt nicht besser als Raten.
    """
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    by_chance = sum(first.count(c) * second.count(c) for c in set(first)) / n ** 2
    if by_chance == 1:
        return None  # beide haben nur eine einzige Kategorie benutzt
    return (observed - by_chance) / (1 - by_chance)


def compare(first_file, second_file):
    """Gibt den Vergleich aus und zeigt alle Zeilen, bei denen die Kategorien abweichen."""
    first, second = read_labels(first_file), read_labels(second_file)
    if [text for text, _ in first] != [text for text, _ in second]:
        raise ValueError("Die beiden Tabellen gehören nicht zum selben Transkript")
    a, b = [label for _, label in first], [label for _, label in second]
    same = sum(x == y for x, y in zip(a, b))
    kappa = cohens_kappa(a, b)
    number = "nicht berechenbar" if kappa is None else f"{kappa:.2f}".replace(".", ",")
    print(f"{same} von {len(a)} Zeilen gleich ({same / len(a):.0%}), Cohens Kappa {number}")
    for (text, x), (_, y) in zip(first, second):
        if x != y:
            print(f"  {x} / {y}: {text}")
    return kappa


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    compare(sys.argv[1], sys.argv[2])
