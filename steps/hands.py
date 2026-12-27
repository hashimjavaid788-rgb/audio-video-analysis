"""Schritt 2: findet gehobene Hände im Video (Computer Vision).

1. Das Pose-Modell RTMO findet in jedem Bild die Personen und je 17 Körperpunkte.
2. Eine feste Regel entscheidet anhand der Punkte, ob eine Hand oben ist.
3. Aus vielen Einzelbildern wird eine Meldung mit Anfang und Ende.

Personen heißen nur P1, P2 und so weiter. Gesichter werden nicht erkannt, und es
werden weder Gefühle noch Aufmerksamkeit geschätzt.
"""
import contextlib
import io
from pathlib import Path

import numpy as np

from steps.tables import number, read_table, write_table

FIELDS = ["Start", "Ende", "Person", "X", "Y"]
PREVIEW_WIDTH = 960  # größer muss das Kontrollvideo nicht sein

# Nummern der Körperpunkte im COCO-Format
NOSE, EYES = 0, (1, 2)
SHOULDERS = (5, 6)
ARMS = [(5, 7, 9), (6, 8, 10)]  # links und rechts: Schulter, Ellenbogen, Handgelenk
LINES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (0, 5), (0, 6)]

# rtmlib wirft normalerweise alles unter 0,7 weg. Kleine Personen weiter hinten gehen dann verloren.
MIN_PERSON = 0.1
MIN_POINT = 0.3

# Grenzen für Meldungen, dieselben wie bei Bühler et al. (2023), siehe experiment/README.md
MAX_GAP = 4      # kürzere Lücken gehören zur selben Meldung
MIN_LENGTH = 1   # kürzere Bewegungen zählen nicht


def load_model(size="s", device="cpu"):
    """size: "s", "m", "l" oder der Pfad zu einer eigenen ONNX-Datei von RTMO."""
    from rtmlib import RTMO, Body
    names = {"s": "lightweight", "m": "balanced", "l": "performance"}
    file = Body.RTMO_MODE[names[size]]["pose"] if size in names else str(size)
    with contextlib.redirect_stdout(io.StringIO()):  # rtmlib schreibt sonst den ganzen Pfad mit Benutzernamen hin
        return RTMO(file, score_thr=MIN_PERSON, backend="onnxruntime", device=device)


def body_size(points):
    """Schulterbreite oder Abstand zwischen Nase und Schultern, je nachdem, was größer ist."""
    middle = points[list(SHOULDERS)].mean(axis=0)
    return max(np.linalg.norm(points[5] - points[6]), np.linalg.norm(points[NOSE] - middle), 1e-6)


def find_people(model, frame, tiles=1):
    """Gibt für jede Person (17 Punkte, 17 Sicherheiten) zurück.

    Mit tiles=2 sucht das Modell zusätzlich in vier überlappenden, vergrößerten Ausschnitten.
    Das findet kleine Personen besser, dauert aber fünfmal so lange.
    """
    height, width = frame.shape[:2]
    parts = [(0, 0, frame)]
    if tiles > 1:
        w, h = int(width / tiles * 1.2), int(height / tiles * 1.2)
        for x in np.linspace(0, width - w, tiles, dtype=int):
            for y in np.linspace(0, height - h, tiles, dtype=int):
                parts.append((x, y, frame[y:y + h, x:x + w]))

    poses = []
    for x, y, part in parts:
        for points, scores in zip(*model(part)):
            if min(scores[5], scores[6]) >= MIN_POINT:
                poses.append((points + (x, y), scores))

    # Dieselbe Person wird oft mehrfach gefunden. Nur die sicherste Pose bleibt übrig.
    poses.sort(key=lambda pose: pose[1][:11].sum(), reverse=True)
    people = []
    for points, scores in poses:
        middle = points[list(SHOULDERS)].mean(axis=0)
        if all(np.linalg.norm(middle - other[list(SHOULDERS)].mean(axis=0))
               > 0.6 * max(body_size(points), body_size(other)) for other, _ in people):
            people.append((points, scores))
    return people


def hand_is_up(points, scores, rule="streng"):
    """streng: Das Handgelenk ist höher als die Augen.
    locker: Der Unterarm zeigt nach oben und das Handgelenk ist höher als die Schulter.

    In Bildern wächst y nach unten. "Höher" bedeutet deshalb ein kleineres y.
    """
    for shoulder, elbow, wrist in ARMS:
        if scores[wrist] < MIN_POINT:
            continue
        if rule == "streng":
            if points[wrist][1] < min(points[eye][1] for eye in EYES):
                return True
        elif scores[elbow] >= MIN_POINT and points[wrist][1] < points[shoulder][1]:
            sideways, up = abs(points[wrist][0] - points[elbow][0]), points[elbow][1] - points[wrist][1]
            if np.degrees(np.arctan2(sideways, up)) < 40:  # 0 Grad = senkrecht nach oben
                return True
    return False


class Tracker:
    """Gibt jeder Person einen Namen, den sie über mehrere Bilder behält.

    Wer in der Nähe der letzten Stelle auftaucht, gilt als dieselbe Person. Nach zwei
    Sekunden ohne Treffer wird ein neuer Name vergeben.
    """

    def __init__(self):
        self.people = {}  # Name: (Mitte der Schultern, Körpergröße, zuletzt gesehen)
        self.count = 0

    def update(self, poses, time):
        self.people = {name: p for name, p in self.people.items() if time - p[2] <= 2}
        places = [(points[list(SHOULDERS)].mean(axis=0), body_size(points)) for points, _ in poses]
        pairs = sorted((np.linalg.norm(middle - p[0]) / max(size, p[1]), i, name)
                       for i, (middle, size) in enumerate(places) for name, p in self.people.items())
        names = {}
        for distance, i, name in pairs:  # die nächsten Paare zuerst
            if distance < 1 and i not in names and name not in names.values():
                names[i] = name
        for i, (middle, size) in enumerate(places):
            if i not in names:
                self.count += 1
                names[i] = f"P{self.count}"
            self.people[names[i]] = (middle, size, time)
        return [names[i] for i in range(len(poses))]


def to_events(up, fps):
    """Macht aus einer Reihe von True und False (ein Wert pro Bild) Meldungen (start, ende).

    Zuerst entscheidet in jeder Sekunde die Mehrheit der Bilder. Das entfernt einzelne Ausreißer.
    """
    half = int(fps // 2)
    padded = [False] * half + list(up) + [False] * half
    smooth = [sum(padded[i:i + 2 * half + 1]) > half for i in range(len(up))]

    events = []
    for i, value in enumerate(smooth):
        if not value:
            continue
        if events and (i - events[-1][1]) / fps < MAX_GAP:
            events[-1][1] = i + 1
        else:
            events.append([i, i + 1])
    return [(start / fps, end / fps) for start, end in events if (end - start) / fps >= MIN_LENGTH]


def read_frames(video, fps):
    """Gibt (Zeit, Bild) zurück, genau fps Bilder pro Sekunde.

    ffmpeg liest auch den Ton. So haben Ton und Bild dieselbe Zeitachse, auch bei
    Handyvideos mit schwankender Bildrate.
    """
    import imageio_ffmpeg
    # Mehr als 1920 Pixel Breite bringen nichts, das Modell verkleinert ohnehin.
    filters = f"fps={fps}:start_time=0,scale='min(1920,iw)':-2"
    stream = imageio_ffmpeg.read_frames(str(video), pix_fmt="bgr24", output_params=["-vf", filters])
    try:
        width, height = next(stream)["size"]
    except (OSError, RuntimeError, StopIteration):
        raise ValueError(f"Kein Bild in der Aufnahme: {video}") from None
    for number, data in enumerate(stream):
        yield number / fps, np.frombuffer(data, np.uint8).reshape(height, width, 3)


def draw(frame, people, names, up):
    """Zeichnet die Skelette auf ein stark verpixeltes Bild. Gesichter sind nicht mehr zu sehen."""
    import cv2
    scale = min(1, PREVIEW_WIDTH / frame.shape[1])
    height, width = (int(side * scale) // 2 * 2 for side in frame.shape[:2])  # H.264 braucht gerade Zahlen
    people = [(points * scale, scores) for points, scores in people]
    largest = max([body_size(points) for points, _ in people], default=0)
    block = int(max(width / 48, largest / 3))
    small = cv2.resize(frame, (max(1, width // block), max(1, height // block)), interpolation=cv2.INTER_AREA)
    picture = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    picture = cv2.addWeighted(picture, 0.6, np.full_like(picture, 40), 0.4, 0)
    thick = max(2, width // 320)
    for (points, scores), name, raised in zip(people, names, up):
        colour = (40, 150, 255) if raised else (190, 210, 90)  # OpenCV speichert Blau, Grün, Rot
        for a, b in LINES:
            if min(scores[a], scores[b]) >= MIN_POINT:
                cv2.line(picture, points[a].astype(int).tolist(), points[b].astype(int).tolist(),
                         colour, thick, cv2.LINE_AA)
        x, y = points[NOSE].astype(int)
        cv2.circle(picture, (int(x), int(y)), int(body_size(points) * 0.35), colour, thick, cv2.LINE_AA)
        text = name + (" meldet sich" if raised else "")
        # Ein dunkles Feld hinter der Schrift, damit sie auch auf hellem Grund lesbar ist
        font, letter, bold = cv2.FONT_HERSHEY_SIMPLEX, width / 1050, max(1, thick // 2)
        left, base = int(x + body_size(points) * 0.45), int(y)
        (wide, high), below = cv2.getTextSize(text, font, letter, bold)
        cv2.rectangle(picture, (left - 4, base - high - 4), (left + wide + 4, base + below), (30, 30, 30), -1)
        cv2.putText(picture, text, (left, base), font, letter, colour, bold, cv2.LINE_AA)
    return picture


def read_events(path):
    """Liest Meldungen als (start, ende, person). In einer selbst gezählten Tabelle darf Person fehlen."""
    return sorted((number(row["Start"]), number(row["Ende"]), row.get("Person") or "")
                  for row in read_table(path, ["Start", "Ende"]) if row["Start"])


def find_raised_hands(video, folder, model="s", tiles=1, rule="streng", device="cpu", fps=3):
    """Schreibt Meldungen.csv und das verpixelte Kontrollvideo Vorschau.mp4 (ohne Ton).

    fps: so viele Bilder pro Sekunde schaut sich das Programm an.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    engine = load_model(model, device)
    tracker = Tracker()
    raised, places = {}, {}  # pro Person: Nummern der Bilder mit gehobener Hand, Stelle im Bild
    movie, count = None, 0

    for count, (time, frame) in enumerate(read_frames(video, fps), start=1):
        if count % (fps * 60) == 0:
            print(f"    {count // (fps * 60)} min des Videos geschafft", flush=True)
        people = find_people(engine, frame, tiles)
        names = tracker.update(people, time)
        up = [hand_is_up(points, scores, rule) for points, scores in people]
        for (points, _), name, is_up in zip(people, names, up):
            if is_up:
                raised.setdefault(name, set()).add(count - 1)
                # Stelle im Bild in Prozent, damit man die Person im Video wiederfindet
                middle = points[list(SHOULDERS)].mean(axis=0) / (frame.shape[1], frame.shape[0]) * 100
                places.setdefault(name, middle.round().astype(int).tolist())
        picture = draw(frame, people, names, up)
        if movie is None:
            movie = open_movie(folder / "Vorschau.mp4", picture.shape[1], picture.shape[0], fps)
        movie.send(picture[:, :, ::-1].copy(order="C"))
    if movie:
        movie.close()

    events = [(round(start, 1), round(end, 1), name, *places[name])
              for name, frames in raised.items()
              for start, end in to_events([i in frames for i in range(count)], fps)]
    return write_table(folder / "Meldungen.csv", FIELDS, sorted(events))


def open_movie(path, width, height, fps):
    import imageio_ffmpeg
    movie = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps, macro_block_size=2,
                                        quality=6, output_params=["-movflags", "+faststart"])
    movie.send(None)  # startet ffmpeg
    return movie
