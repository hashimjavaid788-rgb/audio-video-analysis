"""Tests für das Bild. Statt des Pose-Modells gibt es gezeichnete Figuren mit bekannten Punkten."""
import subprocess

import numpy as np
import pytest

import steps.hands as h
from checks.hands_check import match
from steps.hands import Tracker, draw, find_people, find_raised_hands, hand_is_up, read_events, read_frames, to_events


def person(x=160, y=120, wrist=(-30, 75), elbow=(-30, 40), sure=1.0):
    """Eine sitzende Figur. x und y: Mitte der Schultern. Rechter Arm relativ dazu, in Pixeln."""
    points = np.zeros((17, 2))
    points[0] = 0, -40                              # Nase
    points[1:5] = (5, -45), (-5, -45), (12, -42), (-12, -42)
    points[5:7] = (25, 0), (-25, 0)                 # Schultern
    points[7], points[9] = (30, 40), (30, 75)       # linker Arm hängt
    points[8], points[10] = elbow, wrist
    points[11:] = (15, 80), (-15, 80), (15, 120), (-15, 120), (15, 160), (-15, 160)
    scores = np.ones(17)
    scores[10] = sure
    return points + (x, y), scores


UP = {"elbow": (-35, -30), "wrist": (-35, -90)}
ELBOW_ON_TABLE = {"elbow": (-35, 30), "wrist": (-32, -20)}  # Unterarm senkrecht, Hand neben dem Gesicht
HAND_ON_CHIN = {"elbow": (-35, 40), "wrist": (-3, -25)}


# Regel

@pytest.mark.parametrize("arm, strict, loose", [
    ({}, False, False), (UP, True, True), (ELBOW_ON_TABLE, False, True), (HAND_ON_CHIN, False, True)])
def test_rules(arm, strict, loose):
    """Die Hand am Kinn ist ein bekannter Fehler der lockeren Regel."""
    assert hand_is_up(*person(**arm), "streng") is strict
    assert hand_is_up(*person(**arm), "locker") is loose


def test_unsure_points_do_not_count():
    assert not hand_is_up(*person(**UP, sure=0.1), "streng")


# Personen finden

def test_same_person_counts_once():
    poses = [person(), person(x=166), person(x=300)]
    model = lambda frame: (np.array([p for p, _ in poses]), np.array([s for _, s in poses]))
    assert len(find_people(model, np.zeros((240, 480, 3), np.uint8))) == 2


def test_empty_answer_of_rtmlib_is_ignored():
    """Findet rtmlib niemanden, liefert es trotzdem eine Pose, in der alles 0 ist."""
    model = lambda frame: (np.zeros((1, 17, 2)), np.zeros((1, 17)))
    assert find_people(model, np.zeros((240, 320, 3), np.uint8)) == []


def test_tiles_give_positions_in_the_whole_picture():
    frame = np.zeros((400, 800, 3), np.uint8)
    frame[300, 700] = 255  # ein heller Punkt steht für eine Person

    def model(part):
        y, x = np.argwhere(part[:, :, 0])[0] if part.any() else (0, 0)
        points, scores = person(x, y)
        return points[None], scores[None] * part.any()

    people = find_people(model, frame, tiles=2)
    assert len(people) == 1
    assert people[0][0][5:7].mean(axis=0).tolist() == [700, 300]


# Personen verfolgen

def test_names_stay_while_people_move():
    tracker = Tracker()
    for i in range(20):  # eine Person steht auf, die andere bleibt sitzen
        assert tracker.update([person(100, 200 - 4 * i), person(300, 200)], i / 5) == ["P1", "P2"]
    assert tracker.update([person(300, 200), person(100, 120)], 4) == ["P2", "P1"]  # andere Reihenfolge


def test_someone_else_gets_a_new_name():
    tracker = Tracker()
    assert tracker.update([person(100, 200)], 0) == ["P1"]
    assert tracker.update([person(500, 200)], 0.2) == ["P2"]


def test_new_name_after_two_seconds():
    tracker = Tracker()
    assert tracker.update([person()], 0) == ["P1"]
    assert tracker.update([person()], 1.8) == ["P1"]
    assert tracker.update([person()], 5) == ["P2"]


# Meldungen

def events(fps, *parts):
    """events(5, (2, False), (3, True)): 2 s unten, dann 3 s oben, bei 5 Bildern pro Sekunde."""
    return to_events([value for length, value in parts for _ in range(round(length * fps))], fps)


@pytest.mark.parametrize("fps", [3, 5])
def test_events(fps):
    assert events(fps, (2, False), (3, True), (2, False)) == [(2, 5)]


@pytest.mark.parametrize("fps", [3, 5])
def test_outliers_and_short_movements_are_dropped(fps):
    single = 1 / fps  # ein einziges Bild
    assert events(fps, (2, False), (single, True), (2, False), (single, True), (2, False)) == []
    assert events(fps, (2, False), (0.7, True), (2, False)) == []


@pytest.mark.parametrize("fps", [3, 5])
def test_short_gaps_are_closed(fps):
    assert events(fps, (2, True), (3, False), (2, True)) == [(0, 7)]
    assert events(fps, (2, True), (5, False), (2, True)) == [(0, 2), (7, 9)]


# Video

@pytest.fixture
def video(tmp_path):
    import imageio_ffmpeg
    file = tmp_path / "video.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc=size=320x240:rate=30:duration=4", "-pix_fmt", "yuv420p", str(file)], check=True)
    return file


def test_five_pictures_per_second(video):
    frames = list(read_frames(video, 5))
    assert [time for time, _ in frames] == pytest.approx([i / 5 for i in range(20)])
    assert frames[0][1].shape == (240, 320, 3)


def test_late_picture_keeps_its_time(tmp_path):
    """Das Bild beginnt 1 s nach dem Ton und wird nach einer weiteren Sekunde hell."""
    import imageio_ffmpeg
    file = tmp_path / "spaet.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=duration=4", "-itsoffset", "1",
                    "-f", "lavfi", "-i", "color=c=black:s=160x120:r=25:d=3,drawbox=c=white:t=fill:enable='gte(t,1)'",
                    str(file)], check=True)
    bright = [time for time, frame in read_frames(file, 5) if frame.mean() > 128]
    assert bright[0] == pytest.approx(2, abs=0.21)


def test_sound_only(tmp_path):
    import imageio_ffmpeg
    file = tmp_path / "ton.mp3"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi",
                    "-i", "sine=duration=1", str(file)], check=True)
    with pytest.raises(ValueError, match="Kein Bild"):
        list(read_frames(file, 5))


def test_video_to_table(tmp_path, video, monkeypatch):
    calls = iter(range(100))

    def model(frame):
        points, scores = person(**(UP if 5 <= next(calls) < 15 else {}))  # Hand oben von Sekunde 1 bis 3
        return points[None], scores[None]

    monkeypatch.setattr(h, "load_model", lambda *a: model)
    file = find_raised_hands(video, tmp_path, fps=5)
    assert read_events(file) == [(1, 3, "P1")]
    assert file.read_text(encoding="utf-8-sig").splitlines()[1] == "1,0;3,0;P1;50;50"  # Mitte des Bilds
    assert len(list(read_frames(tmp_path / "Vorschau.mp4", 5))) == 20


def test_preview_shows_no_details():
    """Im Kontrollbild besteht jeder Block nur noch aus einer Farbe."""
    noise = np.random.default_rng(0).integers(0, 255, (480, 960, 3), np.uint8)
    picture = draw(noise, [person(x=100)], ["P1"], [False])
    right = picture[:, 480:]  # hier steht keine Figur
    assert len(np.unique(right.reshape(-1, 3), axis=0)) <= 24 * 25


def test_preview_stays_small():
    assert draw(np.zeros((1080, 1920, 3), np.uint8), [person()], ["P1"], [True]).shape == (540, 960, 3)


# Prüfung

def test_match_counts_every_event_once():
    human = [(1, 3), (10, 12), (20, 21)]
    machine = [(1.4, 3.2), (2.9, 3.4), (30, 31)]
    assert match(human, machine) == {0: 0}  # eine gefunden, zwei übersehen, zwei falsch
    assert match([(1, 3), (3.5, 4)], [(1, 5)]) == {0: 0}  # eine erkannte Meldung kann nicht zwei echte sein
