"""Prüft, wie gut gehobene Hände erkannt werden.

    python -m checks.hands_check beispiel/Unterricht_Meldungen.csv Ergebnisse/Unterricht/Meldungen.csv

In der ersten Tabelle stehen Start und Ende jeder Meldung, die ein Mensch im Video sieht.
"""
import sys

from steps.hands import read_events


def match(human, machine):
    """Ordnet jeder echten Meldung höchstens eine erkannte zu, die sich zeitlich mit ihr überschneidet."""
    pairs = sorted(((min(h[1], m[1]) - max(h[0], m[0]), i, j)
                    for i, h in enumerate(human) for j, m in enumerate(machine)), reverse=True)
    found = {}
    for shared, i, j in pairs:  # die größten Überschneidungen zuerst
        if shared > 0 and i not in found and j not in found.values():
            found[i] = j
    return found


def main(human_file, machine_file):
    human, machine = read_events(human_file), read_events(machine_file)
    found = match(human, machine)
    print(f"Meldungen im Video: {len(human)}. Gefunden: {len(found)}, übersehen: {len(human) - len(found)}, "
          f"falsch: {len(machine) - len(found)}")
    if human and machine:
        # Precision: Wie viele erkannte Meldungen stimmen? Recall: Wie viele echte wurden gefunden?
        precision, recall = len(found) / len(machine), len(found) / len(human)
        f1 = 2 * precision * recall / (precision + recall) if found else 0
        print(f"Precision {precision:.2f}, Recall {recall:.2f}, F1 {f1:.2f}".replace(".", ","))
    if found:
        late = sum(abs(human[i][0] - machine[j][0]) for i, j in found.items()) / len(found)
        print(f"Der Anfang liegt im Mittel {late:.1f} s daneben".replace(".", ","))
    # Mit den Zeiten findet man die Stellen im Video wieder und sieht, woran es lag.
    for text, events in [("Übersehen", [h for i, h in enumerate(human) if i not in found]),
                         ("Falsch", [m for j, m in enumerate(machine) if j not in found.values()])]:
        for start, end, person in events:
            print(f"  {text}: {start} bis {end} s {person}".rstrip())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
