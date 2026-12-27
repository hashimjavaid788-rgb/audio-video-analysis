"""Wertet Unterrichtsvideos aus: Ton, Bild und beides zusammen.

    python pipeline.py beispiel/Unterricht.mp4
    python pipeline.py Aufnahmen --profil server

Jede Aufnahme bekommt einen eigenen Ordner unter Ergebnisse. Was schon fertig ist, wird nicht
noch einmal gerechnet. Von Hand korrigierte Tabellen bleiben deshalb erhalten.
"""
import argparse
import hashlib
import json
import sys
import time
from importlib.metadata import distributions
from pathlib import Path

from steps.analyse import read_transcript, speaker_stats
from steps.classify import classify
from steps.hands import find_raised_hands, read_events
from steps.link import FIELDS as WAIT_FIELDS, find_teacher, waiting_times
from steps.page import write_page, write_subtitles
from steps.report import report, summary
from steps.tables import read_table, write_table
from steps.transcribe import transcribe

PROFILES = {
    "laptop": {"whisper": "turbo", "pose": "s", "kacheln": 1, "bilder": 3, "geraet": "cpu"},
    "server": {"whisper": "large-v3", "pose": "l", "kacheln": 2, "bilder": 5, "geraet": "cuda"},
}
VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
SOUND = {".mp3", ".m4a", ".wav"}
# Hochzählen, wenn sich an der Spracherkennung etwas ändert. Dann rechnet die Pipeline den Ton neu.
SOUND_VERSION = 3
# Mit einer Grafikkarte heißt onnxruntime anders.
PACKAGES = ("faster-whisper", "sherpa-onnx", "rtmlib", "onnxruntime", "onnxruntime-gpu")


def run_step(name, file, settings, work):
    """Rechnet einen Schritt nur, wenn sein Ergebnis fehlt oder andere Einstellungen gelten.

    In Ablauf.json steht, womit und wie lange gerechnet wurde.
    """
    log_file = file.parent / "Ablauf.json"
    log = json.loads(log_file.read_text(encoding="utf-8")) if log_file.exists() else {}
    if file.exists():
        if log.get(name, {}).get("Einstellungen") == settings:
            print(f"  {name}: schon fertig")
            return
        file.replace(file.with_name(file.stem + "_alt.csv"))  # Korrekturen gehen nicht verloren
    print(f"  {name}: läuft ...", flush=True)
    start = time.perf_counter()
    work()
    seconds = round(time.perf_counter() - start, 1)
    print(f"  {name}: fertig nach {seconds} s")
    installed = {d.name.lower().replace("_", "-"): d.version for d in distributions()}
    versions = {name: installed[name] for name in PACKAGES if name in installed}
    log[name] = {"Einstellungen": settings, "Sekunden": seconds, "Versionen": versions}
    log_file.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")


def run(recording, folder, whisper="turbo", sprache="de", pose="s", kacheln=1, bilder=3, geraet="cpu",
        regel="streng", sprecher=True, personen=None, lehrkraft=None, llm=None):
    """Alle Schritte für eine Aufnahme. Gibt die wichtigsten Zahlen zurück."""
    recording, folder = Path(recording), Path(folder)
    if not recording.is_file():
        raise FileNotFoundError(f"Aufnahme nicht gefunden: {recording}")
    folder.mkdir(parents=True, exist_ok=True)
    size = recording.stat().st_size  # andere Datei unter demselben Namen: neu rechnen

    transcript = folder / "Transkript.csv"
    run_step("Ton: Transkript und Sprecher", transcript,
             {"Fassung": SOUND_VERSION, "Aufnahme": size, "Whisper": whisper, "Sprache": sprache,
              "Sprecher": sprecher, "Personen": personen},
             lambda: transcribe(recording, folder, whisper, None if sprache == "auto" else sprache, geraet,
                                sprecher, personen))
    rows = read_transcript(transcript)

    raises = None
    if recording.suffix.lower() not in SOUND:
        run_step("Bild: gehobene Hände", folder / "Meldungen.csv",
                 {"Aufnahme": size, "Pose": pose, "Kacheln": kacheln, "Bilder pro Sekunde": bilder, "Regel": regel},
                 lambda: find_raised_hands(recording, folder, pose, kacheln, regel, geraet, bilder))
        raises = read_events(folder / "Meldungen.csv")

    labels = None
    if llm:
        # Ändert jemand das Transkript, passen die alten Kategorien nicht mehr dazu.
        state = hashlib.sha256(transcript.read_bytes()).hexdigest()[:12]
        run_step("Sprachmodell: Kategorien", folder / "Kategorien_Modell.csv", {"Modell": llm, "Transkript": state},
                 lambda: classify(transcript, folder, llm))
        labels = [row["Kategorie"] for row in read_table(folder / "Kategorien_Modell.csv", ["Kategorie"])]

    names = [name for name, *_ in speaker_stats(rows)]
    if lehrkraft and lehrkraft not in names:
        raise ValueError(f'"{lehrkraft}" steht nicht im Transkript. Dort gibt es: {", ".join(names)}')
    teacher = lehrkraft or find_teacher(rows)
    waits = waiting_times(rows, raises or [], teacher)
    write_table(folder / "Wartezeiten.csv", WAIT_FIELDS, waits)
    report(folder, recording.stem, rows, raises, waits, teacher, labels)
    write_subtitles(folder / "Untertitel.srt", rows)
    page = write_page(folder, recording, recording.stem, rows, raises, teacher)
    print(f"  Zum Ansehen im Browser öffnen: {page}")
    return summary(rows, raises, waits, teacher)


def find_recordings(path):
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in VIDEO | SOUND)
    return [path]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("aufnahme", type=Path, help="eine Aufnahme oder ein Ordner mit Aufnahmen")
    parser.add_argument("--ordner", type=Path, default=Path("Ergebnisse"), help="wohin die Ergebnisse kommen")
    parser.add_argument("--profil", choices=PROFILES, default="laptop", help="Voreinstellung für den Rechner")
    parser.add_argument("--whisper", help="tiny, base, small, medium, turbo oder large-v3")
    parser.add_argument("--sprache", default="de", help="de, en und so weiter, oder auto zum Erkennen")
    parser.add_argument("--pose", help="s, m, l oder eine eigene ONNX-Datei")
    parser.add_argument("--kacheln", type=int, help="2 findet kleine Personen besser, dauert aber fünfmal so lange")
    parser.add_argument("--bilder", type=int, help="so viele Bilder pro Sekunde werden angesehen")
    parser.add_argument("--geraet", choices=["cpu", "cuda"])
    parser.add_argument("--regel", choices=["streng", "locker"], default="streng", help="wann eine Hand als gehoben gilt")
    parser.add_argument("--ohne-sprecher", dest="sprecher", action="store_false", help="nicht schätzen, wer redet")
    parser.add_argument("--personen", type=int, help="Zahl der Personen, die reden, falls bekannt")
    parser.add_argument("--lehrkraft", help='Name im Transkript, zum Beispiel "Sprecher 2"')
    parser.add_argument("--llm", help="Modell in Ollama, zum Beispiel gemma3:4b")
    options = vars(parser.parse_args())
    path, target, profile = options.pop("aufnahme"), options.pop("ordner"), PROFILES[options.pop("profil")]
    for name, value in profile.items():
        if options[name] is None:
            options[name] = value

    recordings = find_recordings(path)
    if not recordings:
        parser.error(f"Keine Aufnahmen in {path}")
    if len({r.stem for r in recordings}) < len(recordings):
        parser.error("Zwei Aufnahmen haben denselben Namen")
    overview, failed = [], 0
    for recording in recordings:
        print(recording.name)
        try:
            numbers = run(recording, target / recording.stem, **options)
            overview.append((recording.name, *[value for _, value in numbers]))
            header = ["Aufnahme"] + [name for name, _ in numbers]
        except Exception as error:  # eine kaputte Datei soll die anderen nicht aufhalten
            print(f"  Fehler ({type(error).__name__}): {error}")
            failed += 1
    if overview:
        file = write_table(target / "Uebersicht.csv", header, overview)
        print(f"Fertig: {len(overview)} von {len(recordings)} Aufnahmen, Zahlen in {file}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
