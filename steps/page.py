"""Schritt 6: eine Seite für den Browser, auf der man das Ergebnis ansieht, anhört und korrigiert.

Die Seite lädt nichts aus dem Internet. Das Video bleibt, wo es ist, die Seite verweist nur darauf.
"""
import json
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

from steps.analyse import intervals

TEMPLATE = Path(__file__).with_name("page.html")
COLOURS = {"Rede": "#147d78", "Meldung": "#d27a3c", "Pause": "transparent"}


def clock(seconds):
    """Aus 83.46 wird "1:23,5"."""
    minutes, tenths = divmod(int(seconds * 10 + 0.5), 600)
    hours, minutes = divmod(minutes, 60)
    rest = f"{tenths // 10:02d},{tenths % 10}"
    return f"{hours}:{minutes:02d}:{rest}" if hours else f"{minutes}:{rest}"


def build_log(rows, raises):
    """Alles in der Reihenfolge, in der es passiert: (start, ende, art, wer, text)."""
    log = [(start, end, "Rede", who, text) for start, end, who, text in rows]
    log += [(start, end, "Pause", "", "") for start, end, _ in intervals(rows)[1]]
    log += [(start, end, "Meldung", who, "hebt die Hand") for start, end, who in raises or []]
    return sorted(log)


def log_table(rows, raises):
    """Dasselbe Protokoll als einfache Tabelle für das Notebook."""
    lines = []
    for start, end, kind, who, text in build_log(rows, raises):
        if kind == "Pause":
            text = f"({end - start:.1f} s Pause)".replace(".", ",")
        cell = '<td style="text-align:left;vertical-align:top;padding:4px 14px;{}">{}</td>'
        time = f"{clock(start)} – {clock(end)}"
        lines.append("<tr>" + cell.format(f"white-space:nowrap;border-left:4px solid {COLOURS[kind]}", time)
                     + cell.format("white-space:nowrap", escape(who)) + cell.format("", escape(text)) + "</tr>")
    head = "".join(f'<th style="text-align:left;padding:4px 14px">{name}</th>' for name in ("Zeit", "Wer", "Was"))
    return f'<table style="border-collapse:collapse;font-size:14px"><tr>{head}</tr>{"".join(lines)}</table>'


def write_subtitles(path, rows):
    """Untertitel mit Namen, zum Beispiel für VLC. Auch MAXQDA und ELAN lesen dieses Format."""
    def stamp(seconds):
        ms = round(seconds * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    blocks = [f"{number}\n{stamp(start)} --> {stamp(end)}\n{who}: {text}\n"
              for number, (start, end, who, text) in enumerate(rows, start=1)]
    Path(path).write_text("\n".join(blocks), encoding="utf-8")


def link_to(recording, folder):
    """Weg vom Ergebnisordner zur Aufnahme. Liegt sie auf einem anderen Laufwerk, hilft nur der ganze Pfad."""
    try:
        return quote(Path(os.path.relpath(recording, folder)).as_posix())
    except ValueError:
        return Path(recording).resolve().as_uri()


def write_page(folder, recording, title, rows, raises, teacher):
    data = {
        "titel": title,
        "lehrkraft": teacher,
        "aufnahme": link_to(recording, folder),
        "kontrolle": "" if raises is None else "Vorschau.mp4",
        "protokoll": build_log(rows, raises),
    }
    # Ohne "<" kann ein Text aus dem Transkript das script-Element nicht vorzeitig beenden.
    text = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    path = Path(folder) / "Bericht.html"
    path.write_text(TEMPLATE.read_text(encoding="utf-8").replace("/*DATEN*/null", text), encoding="utf-8")
    return path
