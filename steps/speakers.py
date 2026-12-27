"""Schritt 1b: schätzt, wer wann redet. Läuft lokal mit sherpa-onnx, ohne Konto und Token.

Zwei kleine Modelle arbeiten zusammen: Das erste findet die Stellen, an denen jemand redet.
Das zweite macht aus jeder Stelle eine Zahlenreihe, die die Stimme beschreibt. Stellen mit
ähnlichen Zahlenreihen gehören zur selben Person.
"""
import os
import shutil
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

MODELS = Path.home() / ".cache" / "unterrichtsanalyse"
SOURCE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SPEECH = "sherpa-onnx-pyannote-segmentation-3-0"
VOICE = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"

# So verschieden müssen zwei Stimmen klingen, damit sie als zwei Personen zählen.
# In beiden Beispielen stimmte die Zahl der Personen bei allen Werten von 0,5 bis 0,8.
THRESHOLD = 0.65


def download(address):
    """Lädt eine Datei beim ersten Mal herunter, danach liegt sie auf dem Rechner."""
    target = MODELS / address.split("/")[-1]
    if not target.exists():
        MODELS.mkdir(parents=True, exist_ok=True)
        part = MODELS / (target.name + ".part")
        with urllib.request.urlopen(SOURCE + address) as source, open(part, "wb") as f:
            shutil.copyfileobj(source, f)
        part.replace(target)  # erst umbenennen, wenn alles angekommen ist
    return target


def load_models():
    speech = MODELS / SPEECH / "model.onnx"
    if not speech.exists():
        with tarfile.open(download(f"speaker-segmentation-models/{SPEECH}.tar.bz2")) as archive:
            archive.extract(f"{SPEECH}/model.onnx", MODELS, filter="data")
    return speech, download("speaker-recongition-models/" + VOICE)  # Tippfehler steht so in der Adresse


def detect_turns(samples, people=None):
    """Gibt (start, ende, name) zurück. "Sprecher 1" redet insgesamt am meisten.

    people: Zahl der Personen, falls bekannt. Sonst schätzt das Programm sie.
    """
    import sherpa_onnx as so
    speech, voice = load_models()
    threads = min(4, os.cpu_count() or 1)
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(speech)), num_threads=threads),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(voice), num_threads=threads),
        clustering=so.FastClusteringConfig(num_clusters=people or -1, threshold=THRESHOLD),
    )
    found = so.OfflineSpeakerDiarization(config).process(samples).sort_by_start_time()

    total = defaultdict(float)
    for turn in found:
        total[turn.speaker] += turn.end - turn.start
    ranking = sorted(total, key=total.get, reverse=True)
    return [(turn.start, turn.end, f"Sprecher {ranking.index(turn.speaker) + 1}") for turn in found]
