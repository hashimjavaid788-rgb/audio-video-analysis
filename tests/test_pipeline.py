"""Tests für die Verbindung von Ton und Bild und für den ganzen Ablauf."""
import json
import sys

import openpyxl
import pytest

import pipeline
from steps.analyse import FIELDS
from steps.hands import FIELDS as HAND_FIELDS
from steps.link import find_teacher, waiting_times
from steps.page import build_log, clock, log_table, write_page, write_subtitles
from steps.tables import write_table

T, S = "Lehrkraft", "Sprecher 2"
ROWS = [(0, 3, T, "Guten Morgen."), (4, 10, T, "Warum schwimmt ein Schiff?"),
        (14, 18, S, "Weil es hohl ist."), (20, 22, T, "Und warum sinkt ein Nagel?"),
        (24, 25, S, "Wie bitte?"), (26, 28, S, "Er ist schwer.")]


# Wartezeiten

def test_waiting_times_checked_by_hand():
    raises = [(11.5, 13, "P1"), (12, 13, "P2"), (21, 25, "P1")]
    first, second = waiting_times(ROWS, raises, T)
    assert first[3:] == (2, 1.5, 4)   # zwei Meldungen, die erste 1,5 s nach dem Ende bei 10 s, Antwort nach 4 s
    assert second[3:] == (1, 0, 2)    # die Hand war schon während der Frage oben


def test_nobody_raises_a_hand():
    first, second = waiting_times(ROWS, [(40, 42, "P1")], T)  # 18 s nach der Frage ist zu spät
    assert first[3:5] == (0, None) and second[3:5] == (0, None)


def test_only_questions_of_the_teacher_count():
    assert [w[2] for w in waiting_times(ROWS, [], T)] == ["Warum schwimmt ein Schiff?", "Und warum sinkt ein Nagel?"]
    assert [w[2] for w in waiting_times(ROWS, [], S)] == ["Wie bitte?"]


def test_weak_language_model_does_not_change_waiting_times(tmp_path, video, calls, monkeypatch):
    def all_the_same(transcript, folder, model):
        write_table(folder / "Kategorien_Modell.csv", FIELDS + ["Kategorie"], [(*row, "Sonstiges") for row in ROWS])

    monkeypatch.setattr(pipeline, "classify", all_the_same)
    assert pipeline.run(video, tmp_path / "aus", llm="schwach") == pipeline.run(video, tmp_path / "aus")
    book = openpyxl.load_workbook(tmp_path / "aus" / "Ergebnisse.xlsx")
    assert "Kategorie (Modell)" not in [cell.value for cell in book["Transkript"][3]]  # zweiter Lauf ohne Modell


def test_conversation_has_moved_on():
    """"Wie geht es?", dann redet dieselbe Person lange weiter. Die Hand danach gehört nicht mehr zur Frage."""
    rows = [(4, 6, T, "Hallo, wie geht es?"), (7, 9, T, "Also ich bin Hashim,"), (10, 16, T, "ich habe eine Frage.")]
    assert waiting_times(rows, [(15, 17, "P1")], T)[0][3:5] == (1, 9)
    assert waiting_times(rows, [(18.6, 22, "P1")], T)[0][3:5] == (0, None)


def test_teacher():
    assert find_teacher(ROWS) == T
    assert find_teacher([(0, 1, "Sprecher 2", "a"), (1, 9, "Sprecher 1", "b")]) == "Sprecher 1"


# Protokoll und Seite

def test_clock():
    assert [clock(s) for s in (0, 5.94, 59.96, 83.46, 3723.4)] == ["0:00,0", "0:05,9", "1:00,0", "1:23,5", "1:02:03,4"]


def test_log_is_in_order():
    log = build_log([(0, 3, T, "Wer weiß es?"), (6, 7, S, "Ich.")], [(4, 6.5, "P1")])
    assert [(entry[0], entry[2]) for entry in log] == [(0, "Rede"), (3, "Pause"), (4, "Meldung"), (6, "Rede")]


def test_text_cannot_become_code(tmp_path):
    rows = [(0, 1, T, "</script><script>alert(1)</script>")]
    page = write_page(tmp_path, tmp_path / "Stunde 1 #2.mp4", "Stunde", rows, None, T).read_text(encoding="utf-8")
    assert page.count("</script>") == 1 and "alert(1)" in page
    assert '"aufnahme": "Stunde%201%20%232.mp4"' in page
    assert "<script>" not in log_table(rows, None)


def test_subtitles(tmp_path):
    write_subtitles(tmp_path / "a.srt", [(0.5, 2, T, "Hallo."), (3661.25, 3662, S, "Ja.")])
    assert (tmp_path / "a.srt").read_text(encoding="utf-8") == (
        "1\n00:00:00,500 --> 00:00:02,000\nLehrkraft: Hallo.\n\n2\n01:01:01,250 --> 01:01:02,000\nSprecher 2: Ja.\n")


# Ablauf. Die beiden langsamen Schritte werden durch schnelle ersetzt, die mitzählen.

@pytest.fixture
def calls(monkeypatch):
    done = []

    def sound(recording, folder, *settings):
        if "kaputt" in recording.name:
            raise ValueError("Tonspur konnte nicht gelesen werden")
        done.append("Ton")
        write_table(folder / "Transkript.csv", FIELDS, ROWS)

    def picture(recording, folder, *settings):
        done.append("Bild")
        write_table(folder / "Meldungen.csv", HAND_FIELDS, [(11.5, 13.0, "P1", 50, 50)])

    monkeypatch.setattr(pipeline, "transcribe", sound)
    monkeypatch.setattr(pipeline, "find_raised_hands", picture)
    return done


@pytest.fixture
def video(tmp_path):
    file = tmp_path / "Aufnahmen" / "Stunde01.mp4"
    file.parent.mkdir()
    file.write_bytes(b"Platzhalter")
    return file


def test_settings_reach_the_steps(tmp_path, video, calls, monkeypatch):
    seen = []
    for name in ("transcribe", "find_raised_hands"):
        step = getattr(pipeline, name)
        monkeypatch.setattr(pipeline, name, lambda *args, step=step: seen.append(args[2:]) or step(*args))
    pipeline.run(video, tmp_path / "aus", whisper="turbo", sprache="auto", pose="m", kacheln=2, bilder=4, personen=3)
    assert seen == [("turbo", None, "cpu", True, 3), ("m", 2, "streng", "cpu", 4)]


def test_results(tmp_path, video, calls):
    numbers = dict(pipeline.run(video, tmp_path / "aus"))
    assert numbers["Fragen der Lehrkraft"] == 2 and numbers["Meldungen"] == 1
    assert numbers["Bis zur ersten Meldung, Median (s)"] == 1.5
    assert numbers["Längste Pause (s)"] == 4
    for name in ("Zeitachse.png", "Redezeit.png", "Pausen.png", "Wartezeiten.csv", "Ablauf.json", "Bericht.html",
                 "Untertitel.srt"):
        assert (tmp_path / "aus" / name).stat().st_size > 0
    book = openpyxl.load_workbook(tmp_path / "aus" / "Ergebnisse.xlsx")
    assert book.sheetnames == ["Übersicht", "Zeitachse", "Transkript", "Meldungen", "Wartezeiten", "Pausen", "Methodik"]
    assert book["Wartezeiten"]["E4"].value == 1.5
    assert book["Transkript"]["A5"].value == "0:04,0 – 0:10,0"


def test_unknown_teacher_is_explained(tmp_path, video, calls):
    with pytest.raises(ValueError, match="Dort gibt es: Lehrkraft, Sprecher 2"):
        pipeline.run(video, tmp_path / "aus", lehrkraft="Sprecher 9")


def test_finished_steps_are_skipped(tmp_path, video, calls):
    pipeline.run(video, tmp_path / "aus")
    pipeline.run(video, tmp_path / "aus")
    assert calls == ["Ton", "Bild"]


def test_corrections_survive(tmp_path, video, calls):
    pipeline.run(video, tmp_path / "aus")
    write_table(tmp_path / "aus" / "Transkript.csv", FIELDS, ROWS[:3])  # von Hand gekürzt
    assert dict(pipeline.run(video, tmp_path / "aus"))["Fragen der Lehrkraft"] == 1
    pipeline.run(video, tmp_path / "aus", whisper="base")  # anderes Modell: neu rechnen, alte Datei behalten
    assert calls == ["Ton", "Bild", "Ton"]
    assert len((tmp_path / "aus" / "Transkript_alt.csv").read_text(encoding="utf-8-sig").splitlines()) == 4
    assert json.loads((tmp_path / "aus" / "Ablauf.json").read_text(encoding="utf-8"))


def test_better_recognition_runs_again(tmp_path, video, calls, monkeypatch):
    """Sonst bliebe nach einem Update das alte Transkript stehen."""
    pipeline.run(video, tmp_path / "aus")
    monkeypatch.setattr(pipeline, "SOUND_VERSION", pipeline.SOUND_VERSION + 1)
    pipeline.run(video, tmp_path / "aus")
    assert calls == ["Ton", "Bild", "Ton"]


def test_sound_only_has_no_picture_step(tmp_path, video, calls):
    numbers = dict(pipeline.run(video.rename(video.with_suffix(".mp3")), tmp_path / "aus"))
    assert calls == ["Ton"] and numbers["Meldungen"] is None


def test_one_broken_file_does_not_stop_the_others(tmp_path, video, calls, monkeypatch, capsys):
    video.with_name("kaputt.mp4").write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["pipeline.py", str(video.parent), "--ordner", str(tmp_path / "aus")])
    with pytest.raises(SystemExit) as stop:
        pipeline.main()
    assert stop.value.code == 1 and "1 von 2 Aufnahmen" in capsys.readouterr().out
    assert "Stunde01.mp4" in (tmp_path / "aus" / "Uebersicht.csv").read_text(encoding="utf-8-sig")


def test_profile_and_own_settings(video, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(pipeline, "run", lambda recording, folder, **options: seen.update(options) or [("Zahl", 1)])
    monkeypatch.setattr(sys, "argv", ["pipeline.py", str(video), "--ordner", str(tmp_path), "--profil", "server",
                                      "--whisper", "turbo", "--sprache", "auto"])
    with pytest.raises(SystemExit):
        pipeline.main()
    assert (seen["whisper"], seen["pose"], seen["kacheln"], seen["geraet"]) == ("turbo", "l", 2, "cuda")
    assert seen["bilder"] == 5 and seen["sprache"] == "auto"
