"""Schritt 5: Diagramme und Excel-Bericht."""
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xlsxwriter
from matplotlib.ticker import MultipleLocator

from steps.analyse import intervals, speaker_stats
from steps.link import FIELDS as WAIT_FIELDS
from steps.page import clock

BLUE, GREEN, ORANGE = "#173551", "#147d78", "#d27a3c"
SECTION = 300  # lange Aufnahmen bekommen in der Zeitachse eine Reihe pro 5 Minuten

NOTES = [
    ("Redezeit", "Sprechzeit pro Person. Kurze Lücken innerhalb einer Zeile zählen mit."),
    ("Anteil", "Anteil an der Summe aller Redezeiten. Reden zwei gleichzeitig, zählt die Zeit bei beiden."),
    ("Sprache gesamt", "Zeit, in der überhaupt jemand redet. Gleichzeitiges Reden zählt nur einmal."),
    ("Pausen", "Lücken ab 0,5 s zwischen zwei Zeilen. Stille am Anfang und Ende fehlt. "
               "Nicht erkannte Sprache kann wie eine Pause aussehen."),
    ("Wörter/min", "Wörter pro Minute Redezeit. Bei sehr kurzen Beiträgen wenig aussagekräftig."),
    ("Meldung", "Eine Hand ist mindestens 1 s oben. Lücken unter 4 s zählen zur selben Meldung."),
    ("Fragen", "Zeilen der Lehrkraft, die mit einem Fragezeichen enden. Fehlt es, in der CSV ergänzen."),
    ("Erste Meldung nach", "Zeit vom Ende der Frage bis zur ersten gehobenen Hand. 0 heißt, die Hand war schon "
                           "vorher oben. Leer heißt, dass sich niemand gemeldet hat, bevor 15 s um waren, jemand "
                           "mehr als 5 s geredet hat oder die nächste Frage kam."),
    ("Lehrkraft", "Als Lehrkraft gilt, wer im Transkript so heißt, sonst die Person mit der meisten Redezeit."),
    ("Prüfung", "Alles hier ist automatisch geschätzt. Transkript und Meldungen mit der Aufnahme "
                "vergleichen, in der CSV korrigieren und die Pipeline noch einmal starten."),
]


def comma(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def save_chart(fig, path):
    for ax in fig.axes:
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def draw_timeline(rows, raises, waits, teacher, title, path):
    """Zeigt, wer wann redet und wann eine Hand oben ist."""
    others = sorted({row[2] for row in rows} - {teacher})
    names = [teacher, *others] + (["Meldungen"] if raises is not None else [])
    length = max([row[1] for row in rows] + [event[1] for event in raises or []])
    sections = math.ceil(length / SECTION)
    fig, axes = plt.subplots(sections, 1, squeeze=False, layout="constrained",
                             figsize=(10, 0.9 + sections * (0.5 + 0.42 * len(names))))
    fig.suptitle(title + ": Wer redet, wer meldet sich?", x=0.01, ha="left", color=BLUE)
    for i, ax in enumerate(axes[:, 0]):
        for y, name in enumerate(names):
            if name == "Meldungen":
                bars, colour = [(e[0], e[1] - e[0]) for e in raises], ORANGE
            else:
                bars = [(row[0], row[1] - row[0]) for row in rows if row[2] == name]
                colour = BLUE if name == teacher else GREEN
            ax.broken_barh(bars, (y - 0.32, 0.64), color=colour)
        for _, end, _, _, first, _ in waits:
            ax.plot([end, end], [-0.45, len(names) - 0.55], ":", color="gray", lw=1)
            if first and length <= 120:  # bei langen Aufnahmen wäre die Schrift zu eng
                ax.annotate("", (end + first, len(names) - 1.5), (end, len(names) - 1.5),
                            arrowprops={"arrowstyle": "->", "color": ORANGE, "shrinkA": 0, "shrinkB": 0})
                ax.text(end + first, len(names) - 1.5, f" {comma(first)} s bis zur Meldung", va="center", color=ORANGE)
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlim(i * SECTION, min((i + 1) * SECTION, length * 1.01) if sections == 1 else (i + 1) * SECTION)
        ax.xaxis.set_major_locator(MultipleLocator(5 if length <= 60 else 15 if length <= 180 else 30))
        ax.xaxis.set_major_formatter(lambda x, _: f"{int(x // 60)}:{int(x % 60):02d}")
    axes[-1, 0].set_xlabel("Zeit in der Aufnahme (Minuten:Sekunden). Gepunktet: Ende einer Frage der Lehrkraft")
    save_chart(fig, path)


def draw_speech(stats, title, path):
    fig, ax = plt.subplots(figsize=(8, 1.6 + 0.45 * len(stats)), layout="constrained")
    ax.set_title(title + ": Redezeit", loc="left", pad=14, color=BLUE)
    bars = ax.barh([s[0] for s in stats], [s[1] for s in stats], color=GREEN)
    ax.bar_label(bars, fmt=lambda v: comma(v) + " s", padding=4)
    ax.invert_yaxis()
    ax.margins(x=0.12)
    ax.set_xlabel("Sekunden")
    save_chart(fig, path)


def draw_pauses(pauses, title, path):
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    ax.set_title(title + ": Pausen", loc="left", pad=14, color=BLUE)
    if pauses:
        # Balken stehen dort, wo die Pause in der Aufnahme liegt
        ax.bar([p[0] for p in pauses], [p[2] for p in pauses],
               width=[p[2] for p in pauses], align="edge", color=ORANGE)
        ax.set_xlim(left=0)
        ax.set_xlabel("Zeitpunkt in der Aufnahme (Sekunden)")
        ax.set_ylabel("Dauer (Sekunden)")
    else:
        ax.text(0.5, 0.5, "Keine Pausen ab 0,5 s", ha="center")
    save_chart(fig, path)


def add_sheet(book, styles, title, name, columns, numeric=()):
    """Legt ein Tabellenblatt mit Titel und Kopfzeile an.

    columns: (Name, Breite). numeric: Nummern der Spalten mit Zahlen, ihr Name steht rechts.
    """
    sheet = book.add_worksheet(name)
    sheet.hide_gridlines(2)
    sheet.freeze_panes(3, 0)
    sheet.merge_range(0, 0, 0, len(columns) - 1, f"{title}: {name}", styles["title"])
    sheet.set_row(0, 29)
    sheet.set_row(2, 22)
    for i, (label, width) in enumerate(columns):
        sheet.set_column(i, i, width)
        sheet.write(2, i, label, styles["head right" if i in numeric else "head"])
    sheet.set_landscape()
    sheet.fit_to_pages(1, 0)
    sheet.repeat_rows(0, 2)
    return sheet


def write_overview(sheet, styles, stats, numbers, folder):
    total = sum(s[1] for s in stats)
    last = len(stats) + 3
    for row, (name, seconds, words, rate) in enumerate(stats, start=3):
        sheet.write(row, 0, name, styles["wrap"])
        sheet.write(row, 1, seconds, styles["number"])
        sheet.write(row, 2, words)
        # Echte Formeln, damit man die Rechnung in Excel nachvollziehen kann
        sheet.write_formula(row, 3, f"=C{row + 1}*60/B{row + 1}", styles["number"], rate)
        sheet.write_formula(row, 4, f"=B{row + 1}/SUM(B$4:B${last})", styles["percent"], seconds / total)
    row = last + 1
    for label, value in numbers:
        sheet.write(row, 0, label, styles["head"])
        sheet.write(row, 1, "" if value is None else value, styles["whole" if isinstance(value, int) else "number"])
        row += 1
    sheet.insert_image(row + 1, 0, str(folder / "Redezeit.png"), {"x_scale": 0.7, "y_scale": 0.7})


def summary(rows, raises, waits, teacher):
    """Die wichtigsten Zahlen einer Aufnahme als Liste aus (Name, Wert)."""
    speech, pauses = intervals(rows)
    stats = speaker_stats(rows)
    share = sum(s[1] for s in stats if s[0] == teacher) / sum(s[1] for s in stats) * 100
    first = [w[4] for w in waits if w[4] is not None]
    answer = [w[5] for w in waits if w[5] is not None]
    return [
        ("Sprache gesamt (s)", round(speech, 1)),
        ("Pausen ab 0,5 s", len(pauses)),
        ("Pausen gesamt (s)", round(sum(p[2] for p in pauses), 1)),
        ("Längste Pause (s)", round(max([p[2] for p in pauses], default=0), 1)),
        ("Redeanteil Lehrkraft (%)", None if teacher == "Unbekannt" else round(share, 1)),
        ("Fragen der Lehrkraft", len(waits)),
        ("Meldungen", None if raises is None else len(raises)),
        ("Bis zur ersten Meldung, Median (s)", round(median(first), 1) if first else None),
        ("Bis zur Antwort, Median (s)", round(median(answer), 1) if answer else None),
    ]


def report(folder, title, rows, raises, waits, teacher, labels=None):
    """Erstellt drei Diagramme und Ergebnisse.xlsx. raises ist None, wenn es kein Bild gibt."""
    folder = Path(folder)
    _, pauses = intervals(rows)
    stats = speaker_stats(rows)
    draw_timeline(rows, raises, waits, teacher, title, folder / "Zeitachse.png")
    draw_speech(stats, title, folder / "Redezeit.png")
    draw_pauses(pauses, title, folder / "Pausen.png")

    path = folder / "Ergebnisse.xlsx"
    # Text aus dem Transkript darf nie als Formel oder Link ausgeführt werden
    with xlsxwriter.Workbook(path, {"strings_to_formulas": False, "strings_to_urls": False}) as book:
        styles = {
            "title": book.add_format({"bold": True, "bg_color": BLUE, "font_color": "white", "valign": "vcenter"}),
            "head": book.add_format({"bold": True, "bg_color": GREEN, "font_color": "white", "valign": "vcenter",
                                     "indent": 1}),
            "head right": book.add_format({"bold": True, "bg_color": GREEN, "font_color": "white",
                                           "valign": "vcenter", "align": "right"}),
            "number": book.add_format({"num_format": "0.00", "valign": "vcenter"}),
            "whole": book.add_format({"num_format": "0", "valign": "vcenter"}),
            "percent": book.add_format({"num_format": "0.0%", "valign": "vcenter"}),
            "wrap": book.add_format({"text_wrap": True, "valign": "vcenter", "indent": 1}),
        }

        def fill(name, columns, lines):
            """Ein einfaches Blatt: Zahlen mit zwei Nachkommastellen, Text mit Zeilenumbruch."""
            numeric = [j for j, value in enumerate(lines[0]) if not isinstance(value, str)] if lines else []
            sheet = add_sheet(book, styles, title, name, columns, numeric)
            for i, line in enumerate(lines, start=3):
                for j, value in enumerate(line):
                    style = "wrap" if isinstance(value, str) else "whole" if isinstance(value, int) else "number"
                    sheet.write(i, j, "" if value is None else value, styles[style])
                longest = max((len(v) for v in line if isinstance(v, str)), default=0)
                sheet.set_row(i, min(400, 18 * (1 + longest // 65)))
            if lines:
                sheet.autofilter(2, 0, len(lines) + 2, len(columns) - 1)

        sheet = add_sheet(book, styles, title, "Übersicht",
                          [("Sprecher", 36), ("Redezeit (s)", 19), ("Wörter", 15), ("Wörter/min", 19), ("Anteil", 16)],
                          numeric=(1, 2, 3, 4))
        write_overview(sheet, styles, stats, summary(rows, raises, waits, teacher), folder)

        sheet = book.add_worksheet("Zeitachse")
        sheet.hide_gridlines(2)
        sheet.set_landscape()
        sheet.fit_to_pages(1, 0)
        sheet.insert_image(0, 0, str(folder / "Zeitachse.png"), {"x_scale": 0.8, "y_scale": 0.8})

        def with_time(lines):
            """Setzt die Zeit in Minuten davor. "31:12,5" findet man im Video schneller als 1872,5 s."""
            return [(f"{clock(line[0])} – {clock(line[1])}", *line) for line in lines]

        columns = [("Zeit", 21), ("Start (s)", 11), ("Ende (s)", 11), ("Sprecher", 20), ("Text", 80)]
        if labels:
            fill("Transkript", columns + [("Kategorie (Modell)", 20)],
                 with_time([*row, label] for row, label in zip(rows, labels)))
        else:
            fill("Transkript", columns, with_time(rows))
        if raises is not None:
            fill("Meldungen", [("Zeit", 21), ("Start (s)", 14), ("Ende (s)", 14), ("Person", 20)], with_time(raises))
        fill("Wartezeiten", list(zip(WAIT_FIELDS, [12, 12, 70, 13, 24, 18])), waits)
        fill("Pausen", [("Start (s)", 24), ("Ende (s)", 24), ("Dauer (s)", 24)], pauses)
        fill("Methodik", [("Kennzahl", 26), ("Berechnung und Grenzen", 88)], NOTES)
    return path
