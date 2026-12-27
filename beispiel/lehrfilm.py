"""Holt eine Minute aus einem englischen Lehrfilm, zum Testen mit echten Stimmen.

    python beispiel/lehrfilm.py
    python pipeline.py lehrfilm.mp4 --sprache en

Der Film heißt "Maintaining Classroom Discipline" (McGraw-Hill, 1947). Er liegt im Internet Archive
und ist dort als gemeinfrei markiert: https://archive.org/details/Maintain1947
"""
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import imageio_ffmpeg

FILM = "https://archive.org/download/Maintain1947/Maintain1947.mp4"
START, LENGTH = 464, 62  # Sekunden. Der Lehrer stellt hier zwei Fragen, und die Klasse antwortet.


def cut(url, start, length, target):
    with tempfile.TemporaryDirectory() as folder:
        film = Path(folder) / "film.mp4"
        urllib.request.urlretrieve(url, film)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y", "-ss", str(start),
                        "-t", str(length), "-i", str(film), "-pix_fmt", "yuv420p", str(target)], check=True)


if __name__ == "__main__":
    print("Der Film wird geladen, etwa 80 MB ...", flush=True)
    cut(FILM, START, LENGTH, "lehrfilm.mp4")
    print("Fertig: lehrfilm.mp4")
