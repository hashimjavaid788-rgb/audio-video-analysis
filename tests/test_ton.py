"""Tests für den Ton: Transkript, Sprecher, Kategorien. Läuft ohne Internet, die Modelle sind durch einfache Attrappen ersetzt."""
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import steps.classify as cl
import steps.speakers as sp
import steps.transcribe as tr
from checks.accuracy import main as accuracy_main
from checks.accuracy import normalise, speaker_accuracy, word_errors
from checks.agreement import cohens_kappa, compare
from steps.analyse import count_words, intervals, read_transcript, speaker_stats
from steps.tables import read_table, write_table

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "beispiel" / "Gespraech_Original.csv"
HEAD = "Start;Ende;Sprecher;Text\n"


def save(tmp_path, text, encoding="utf-8"):
    file = tmp_path / "test.csv"
    file.write_text(text, encoding=encoding)
    return file


# Tabellen

def test_semicolon_and_decimal_comma(tmp_path):
    assert read_transcript(save(tmp_path, HEAD + "0,5;1,5;L;Hallo\n")) == [(0.5, 1.5, "L", "Hallo")]


def test_comma_as_delimiter(tmp_path):
    file = save(tmp_path, "Start,Ende,Sprecher,Text\n0,1.5,L,Hallo\n")
    assert read_transcript(file) == [(0, 1.5, "L", "Hallo")]


def test_old_excel_encoding(tmp_path):
    file = save(tmp_path, HEAD + "0;1;Schüler;Größe\n", "cp1252")
    assert read_transcript(file) == [(0, 1, "Schüler", "Größe")]


def test_numbers_are_written_for_german_excel(tmp_path):
    """2.11 würde in einem deutschen Excel zum 2. November."""
    file = write_table(tmp_path / "a.csv", ["Start", "Leer"], [(2.11, None)])
    assert file.read_text(encoding="utf-8-sig").splitlines() == ["Start;Leer", "2,11;"]


def test_missing_column_is_named(tmp_path):
    with pytest.raises(ValueError, match="Sprecher"):
        read_transcript(save(tmp_path, "Start;Ende;Text\n0;1;Hallo\n"))


@pytest.mark.parametrize("line", ["5;3;L;Ende vor Start", "0;1;L;", "abc;1;L;keine Zahl"])
def test_bad_line_is_reported(tmp_path, line):
    with pytest.raises(ValueError, match="Zeile 2"):
        read_transcript(save(tmp_path, HEAD + line + "\n"))


# Rechnen

def test_overlapping_speech_counts_once():
    speech, pauses = intervals([(0, 5, "A", ""), (3, 6, "B", ""), (8, 9, "A", "")])
    assert speech == 7
    assert pauses == [(6, 8, 2)]


def test_numbers_checked_by_hand():
    rows = [(0, 3, "Lehrkraft", "Wie viel ist das?"), (4.5, 6, "Person A", "Ich glaube fünf."),
            (6.3, 8, "Lehrkraft", "Genau.")]
    speech, pauses = intervals(rows)
    assert speech == pytest.approx(6.2)            # 3 + 1,5 + 1,7
    assert [p[2] for p in pauses] == [1.5]         # 0,3 s zählt nicht als Pause
    name, seconds, words, rate = speaker_stats(rows)[0]
    assert (name, words) == ("Lehrkraft", 5)
    assert seconds == pytest.approx(4.7)
    assert rate == pytest.approx(5 * 60 / 4.7)


def test_count_words():
    assert count_words("Geht's mit der Lern-App? Ja!") == 5


# Sprecher zuordnen

def test_word_goes_to_speaker_with_most_overlap():
    assert tr.find_speaker(0, 1, [(0, 0.95, "A"), (0.95, 3, "B")]) == "A"


def test_word_may_start_a_little_before_the_speaker():
    assert tr.find_speaker(4.39, 4.75, [(4.7, 9, "A")]) == "A"


def test_gap_between_two_turns_is_filled():
    """Nichts erkannt, aber kurz davor und danach redet dieselbe Person."""
    assert tr.find_speaker(30.4, 30.8, [(28, 30, "A"), (31.5, 33, "A"), (40, 41, "B")]) == "A"


def test_two_at_once_stays_unknown():
    assert tr.find_speaker(0, 1, [(0, 1, "A"), (0, 1, "B")]) == "Unbekannt"


def test_word_without_speaker_stays_unknown():
    assert tr.find_speaker(0, 1, []) == "Unbekannt"
    assert tr.find_speaker(0, 1, [(5, 6, "A"), (8, 9, "B")]) == "Unbekannt"
    assert tr.find_speaker(0, 1, [(5, 6, "A")]) == "A"  # sonst redet in der ganzen Aufnahme niemand


def test_words_become_lines():
    words = [(0, 1, " Hallo"), (1.1, 1.5, " zusammen"), (3, 3.4, " Ja")]
    turns = [(0, 2, "A"), (2.5, 4, "B")]
    assert tr.assign(words, turns) == [(0, 1.5, "A", "Hallo zusammen"), (3, 3.4, "B", "Ja")]


def test_single_word_does_not_change_the_speaker():
    words = [(0, 0.3, " Ein"), (0.3, 1.5, " Schiff"), (1.5, 1.8, " ist"), (1.8, 2.4, " innen"), (2.4, 3, " hohl.")]
    turns = [(0, 0.2, "A"), (1.2, 3, "B")]
    assert tr.assign(words, turns) == [(1.2, 3, "B", "Ein Schiff ist innen hohl.")]  # ab hier redet B
    assert tr.join_single_words(["A", "A", "B", "B", "B"]) == ["A", "A", "B", "B", "B"]  # zwei Wörter reichen
    assert tr.join_single_words(["A", "B"]) == ["A", "B"]


def test_line_starts_with_the_voice():
    turns = [(0, 4, "A"), (5, 9, "B")]
    assert tr.voice_start(4.2, 8, "B", turns) == 5
    assert tr.voice_start(5.5, 8, "B", turns) == 5.5  # redet schon
    assert tr.voice_start(2, 8, "B", turns) == 2      # 3 s daneben, dann stimmt eher die Stimme nicht
    assert tr.voice_start(4.2, 5.05, "B", turns) == 4.2
    assert tr.voice_start(4.2, 8, "Unbekannt", turns) == 4.2


def test_no_word_gets_lost():
    """Whisper gibt manchen Wörtern die Länge 0. Frühere Fassungen haben sie weggelassen."""
    words = [(41.09, 41.09, " ich"), (41.09, 41.3, " bin"), (41.3, 41.9, " in"), (41.9, 42.6, " Deutschland.")]
    assert tr.assign(words, [(40, 50, "A")]) == [(41.09, 42.6, "A", "ich bin in Deutschland.")]
    assert tr.assign([(5, 5, " Ja.")], [(4, 6, "A")]) == [(5, 5.1, "A", "Ja.")]


def test_long_sentences_are_split_at_a_comma():
    words = [(i, i + 1, f" w{i}" + ("," if i in (1, 6, 10) else "")) for i in range(14)]
    lines = tr.assign(words, [(0, 14, "A")])
    assert [(line[0], line[1]) for line in lines] == [(0, 7), (7, 14)]  # am Komma nahe der Mitte
    assert " ".join(line[3] for line in lines).split() == [w.strip() for _, _, w in words]


def test_every_sentence_gets_its_own_line():
    words = [(0, 0.5, " Genau."), (0.6, 1, " Warum"), (1, 1.4, " ist"), (1.4, 2, " das"), (2, 2.4, " so?")]
    assert [row[3] for row in tr.assign(words, [(0, 3, "A")])] == ["Genau.", "Warum ist das so?"]


def test_most_talkative_speaker_comes_first(monkeypatch):
    """sherpa-onnx nummeriert nach der Reihenfolge. Hier soll Sprecher 1 am meisten reden."""
    so = pytest.importorskip("sherpa_onnx")

    class Turn:
        def __init__(self, start, end, speaker):
            self.start, self.end, self.speaker = start, end, speaker

    class Fake:
        def __init__(self, config):
            pass

        def process(self, samples):
            return self

        def sort_by_start_time(self):
            return [Turn(0, 1, 0), Turn(1, 9, 1), Turn(9, 10, 0)]

    monkeypatch.setattr(so, "OfflineSpeakerDiarization", Fake)
    monkeypatch.setattr(sp, "load_models", lambda: ("a.onnx", "b.onnx"))
    assert [name for _, _, name in sp.detect_turns(np.zeros(10))] == ["Sprecher 2", "Sprecher 1", "Sprecher 2"]


# Aufnahme lesen

@pytest.fixture
def recording(tmp_path):
    import imageio_ffmpeg
    file = tmp_path / "aufnahme.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=gray:s=160x120:d=2",
                    "-f", "lavfi", "-i", "sine=frequency=300:duration=2", str(file)], check=True)
    return file


def test_recording_to_transcript(tmp_path, recording, monkeypatch):
    monkeypatch.setattr(tr, "recognise", lambda *a: [(0, 1, " Guten"), (1, 1.5, " Morgen")])
    monkeypatch.setattr(tr, "detect_turns", lambda *a: [(0, 2, "Sprecher 1")])
    file = tr.transcribe(recording, tmp_path / "Stunde")
    assert read_transcript(file) == [(0, 1.5, "Sprecher 1", "Guten Morgen")]
    assert file.with_name("Transkript_Whisper.csv").read_bytes() == file.read_bytes()
    with pytest.raises(FileExistsError):
        tr.transcribe(recording, tmp_path / "Stunde")


@pytest.mark.parametrize("device, compute_type", [("cpu", "int8"), ("cuda", "float16")])
def test_whisper_gets_numbers_and_the_right_device(tmp_path, recording, monkeypatch, device, compute_type):
    """faster-whisper 1.2.1 darf die Datei nicht selbst öffnen, siehe load_samples."""
    faster_whisper = pytest.importorskip("faster_whisper")
    calls = {}
    monkeypatch.setattr("ctranslate2.set_random_seed", lambda seed: calls.update(seed=seed))

    class FakeModel:
        def __init__(self, model, **settings):
            calls.update(settings)

        def transcribe(self, samples, **settings):
            calls.update(settings, samples=samples)
            return [], None

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeModel)
    tr.extract(recording, tmp_path / "audio.wav")
    tr.recognise(tr.load_samples(tmp_path / "audio.wav"), "small", "de", device)
    assert calls["device"] == device and calls["compute_type"] == compute_type
    assert calls["temperature"][-1] == 0.6  # was darüber liegt, ist geraten
    assert calls["seed"] == 0  # sonst ändert sich das Transkript von Lauf zu Lauf
    assert isinstance(calls["samples"], np.ndarray)
    assert len(calls["samples"]) == pytest.approx(2 * 16000, rel=0.05)  # 2 Sekunden bei 16 kHz

    def example(model, language):
        tr.recognise(calls["samples"], model, language, device)
        return calls["initial_prompt"]

    assert example("turbo", "de") == example("large-v3", "de") == tr.EXAMPLE
    assert example("small", "de") is None and example("turbo", "en") is None


def segment(start, end, text, temperature=0):
    word = SimpleNamespace(start=start, end=end, word=text)
    return SimpleNamespace(start=start, end=end, text=text, words=[word], temperature=temperature)


def test_guessed_sentences_are_replaced():
    """Bei 0,6 hat Whisper nur noch gewürfelt. Zwei solche Sätze direkt hintereinander sind eine Stelle."""
    segments = [segment(1, 4, " Was denkt ihr?", 0.4), segment(5, 6, " Ich mache distress also.", 0.6),
                segment(6.2, 7, " Also congratulations.", 0.6), segment(9, 10, " Bescond.", 0.6),
                segment(11, 12, " Genau.")]
    assert tr.keep_heard(segments) == [(1, 4, " Was denkt ihr?"), (5, 7, tr.UNCLEAR), (9, 10, tr.UNCLEAR),
                                       (11, 12, " Genau.")]


@pytest.mark.parametrize("text, invented", [
    (" Untertitelung des ZDF für funk, 2017", True), (" Untertitel der Amara.org-Community", True),
    (" Haben Sie eine Fahrkarte?", True), (" Untertitel findet ihr unten.", False), (" Wer hat eine Frage?", False)])
def test_known_inventions_are_replaced(text, invented):
    assert tr.keep_heard([segment(1, 2, text)]) == [(1, 2, tr.UNCLEAR if invented else text)]


def test_unclear_part_gets_its_own_line():
    words = [(0, 1, " Und"), (1.1, 2, tr.UNCLEAR), (2.1, 3, " ja"), (3, 3.5, " genau")]
    assert [row[3] for row in tr.assign(words, [(0, 4, "A")])] == ["Und", "(unverständlich)", "ja genau"]


def test_late_sound_keeps_its_time(tmp_path):
    """Der Ton beginnt hier 1,5 s nach dem Bild. Ohne Ausgleich wären alle Wartezeiten falsch."""
    import imageio_ffmpeg
    file, wav = tmp_path / "spaet.mp4", tmp_path / "audio.wav"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=gray:s=160x120:d=4",
                    "-itsoffset", "1.5", "-f", "lavfi", "-i", "sine=frequency=300:duration=2", str(file)], check=True)
    tr.extract(file, wav)
    samples = tr.load_samples(wav)
    assert np.argmax(np.abs(samples) > 0.05) / 16000 == pytest.approx(1.5, abs=0.1)


def test_quiet_voices_get_louder(tmp_path):
    """Erst ein lauter, dann ein zwanzigmal leiserer Ton. Der Unterschied soll sich mindestens halbieren."""
    import imageio_ffmpeg
    file, wav = tmp_path / "leise.wav", tmp_path / "audio.wav"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi",
                    "-i", "sine=frequency=300:duration=12,volume='if(lt(t,6),1,0.05)':eval=frame", str(file)], check=True)

    def difference(even_out):
        tr.extract(file, wav, even_out)
        samples = np.abs(tr.load_samples(wav))
        return samples[16000:3 * 16000].max() / samples[9 * 16000:11 * 16000].max()

    assert difference(False) == pytest.approx(20, rel=0.1)
    assert difference(True) < 10


def test_file_without_sound(tmp_path):
    with pytest.raises(ValueError, match="Tonspur"):
        tr.extract(EXAMPLE, tmp_path / "audio.wav")


# Genauigkeit

def test_word_errors():
    expected = normalise("Das ist ein kurzer Test.")
    assert word_errors(expected, normalise("das ist ein kurzer test")) == 0
    assert word_errors(expected, normalise("das ist kurzer Text heute")) == 3


def test_uncorrected_transcript_is_not_called_perfect(tmp_path, capsys):
    accuracy_main(EXAMPLE, EXAMPLE)
    assert "Zuerst muss ein Mensch" in capsys.readouterr().out


def test_speaker_accuracy_checked_by_hand():
    original = [(0, 6, "Lehrkraft", "a"), (6, 10, "Kind", "b")]
    # Sprecher 1 deckt 6 s der Lehrkraft ab, aber auch 1 s vom Kind. Richtig sind also 6 + 3 von 10 s.
    transcript = [(0, 7, "Sprecher 1", "a"), (7, 10, "Sprecher 2", "b")]
    assert speaker_accuracy(original, transcript) == pytest.approx(0.9)
    assert speaker_accuracy(original, [(0, 10, "Sprecher 1", "a")]) == pytest.approx(0.6)
    assert speaker_accuracy(original, [(0, 10, "Unbekannt", "a")]) == 0


# Kategorien. Statt Ollama antwortet ein kleiner Testserver.

@pytest.fixture
def ollama(monkeypatch):
    questions = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            question = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            questions.append(question)
            label = "Frage" if question["messages"][0]["content"].split("\n\n")[-2].endswith("?") else "Antwort"
            answer = {"message": {"content": json.dumps({"Kategorie": label})}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(cl, "OLLAMA", f"http://127.0.0.1:{server.server_port}/api/chat")
    yield questions
    server.shutdown()


def test_classify_writes_one_category_per_line(tmp_path, ollama):
    rows = read_table(cl.classify(EXAMPLE, tmp_path, "testmodell"), ["Kategorie"])
    assert len(rows) == len(read_transcript(EXAMPLE)) == len(ollama)
    assert rows[1]["Kategorie"] == "Frage" and rows[2]["Kategorie"] == "Antwort"
    allowed = ollama[0]["format"]["properties"]["Kategorie"]["enum"]
    assert allowed == list(cl.read_categories())


def test_missing_ollama_is_explained(monkeypatch):
    monkeypatch.setattr(cl, "OLLAMA", "http://127.0.0.1:9/api/chat")
    with pytest.raises(RuntimeError, match="nicht erreichbar"):
        cl.ask("Test", ["Frage"], "testmodell")


def test_template_is_not_overwritten(tmp_path):
    file = cl.write_template(EXAMPLE, tmp_path)
    file.write_text("schon ausgefüllt", encoding="utf-8")
    cl.write_template(EXAMPLE, tmp_path)
    assert file.read_text(encoding="utf-8") == "schon ausgefüllt"


# Übereinstimmung

def test_kappa_checked_by_hand():
    # 3 von 4 gleich = 0,75. Durch Zufall: (2*3 + 2*1) / 16 = 0,5. Kappa = 0,25 / 0,5
    assert cohens_kappa(["A", "A", "B", "B"], ["A", "A", "A", "B"]) == pytest.approx(0.5)


def test_always_the_same_answer_gives_zero():
    human = ["Frage"] * 7 + ["Antwort"] * 3
    assert cohens_kappa(human, ["Frage"] * 10) == pytest.approx(0)  # trotz 70 % gleicher Zeilen


def test_empty_category_is_reported(tmp_path):
    file = cl.write_template(EXAMPLE, tmp_path)
    with pytest.raises(ValueError, match="Zeile 2"):
        compare(file, file)


def test_different_transcripts_are_refused(tmp_path):
    cl.write_labels(tmp_path / "a.csv", [(0, 1, "L", "Hallo")], ["Frage"])
    cl.write_labels(tmp_path / "b.csv", [(0, 1, "L", "Tschüss")], ["Frage"])
    with pytest.raises(ValueError, match="selben Transkript"):
        compare(tmp_path / "a.csv", tmp_path / "b.csv")
