"""Schritt 4: verbindet Ton und Bild.

Wie lange dauert es nach einer Frage der Lehrkraft, bis sich die erste Person meldet
und bis jemand antwortet?
"""
from steps.analyse import speaker_stats

FIELDS = ["Frage ab", "Frage bis", "Frage", "Meldungen", "Erste Meldung nach (s)", "Antwort nach (s)"]
MAX_WAIT = 15  # spätere Meldungen gehören wahrscheinlich nicht mehr zur Frage
MAX_TALK = 5   # wurde danach schon so lange geredet, geht es wahrscheinlich um etwas anderes


def find_teacher(rows):
    """Die "Lehrkraft", falls der Name im Transkript steht. Sonst die Person, die am meisten redet."""
    stats = speaker_stats(rows)
    if "Lehrkraft" in [name for name, *_ in stats]:
        return "Lehrkraft"
    return max(stats, key=lambda s: s[1])[0]


def last_moment(rows, end):
    """Bis wann eine Meldung noch zu einer Frage gehört, die bei end aufhört."""
    talked = 0
    for start, stop, *_ in rows:
        if start >= end:
            talked += stop - start
            if talked > MAX_TALK:
                return min(end + MAX_WAIT, stop)
    return end + MAX_WAIT


def waiting_times(rows, raises, teacher):
    """Gibt für jede Frage eine Zeile mit den Spalten aus FIELDS zurück.

    Als Frage zählt, was im Transkript mit einem Fragezeichen endet. Die Kategorien des
    Sprachmodells werden hier nicht benutzt. Ein schwaches Modell soll dieses Ergebnis nicht verfälschen.
    """
    questions = [row for row in rows if row[2] == teacher and row[3].endswith("?")]

    result = []
    for i, (start, end, _, text) in enumerate(questions):
        until = last_moment(rows, end)
        if i + 1 < len(questions):
            until = min(until, questions[i + 1][0])  # ab der nächsten Frage zählt alles zu dieser
        hands = [event[0] for event in raises if start <= event[0] < until]
        answers = [row[0] for row in rows if end <= row[0] < until and row[2] not in (teacher, "Unbekannt")]
        # 0 heißt: Die Hand war schon oben, bevor die Frage zu Ende war.
        first = round(max(0, min(hands) - end), 1) if hands else None
        answer = round(min(answers) - end, 1) if answers else None
        result.append((start, end, text, len(hands), first, answer))
    return result
