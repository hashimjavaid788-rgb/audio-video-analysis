"""Experiment: Wie gut klappt die Erkennung in echten Klassenzimmern, und lohnt sich ein eigenes Modell?

Gemessen wird mit 400 beschrifteten Bildern der Central China Normal University:

    git clone --depth 1 https://github.com/CCNUZFW/Student-behavior-detection-system bilder
    pip install scikit-learn
    python -m experiment.classroom_pictures bilder/dataset/coco

Die Bilder zeigen echte Kinder. Sie gehören deshalb nicht in dieses Repository.
Die erste Berechnung dauert ohne Grafikkarte etwa zehn Minuten, danach liegen die Posen in posen.pkl.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from steps.hands import MIN_POINT, SHOULDERS, body_size, find_people, hand_is_up, load_model
from steps.tables import read_table

ROOMS = Path(__file__).with_name("raeume.csv")  # Die Bilder stammen aus nur drei Räumen


def read_labels(folder):
    """Gibt pro Bild eine Liste aus (Rahmen, meldet sich ja/nein) zurück."""
    pictures = {}
    for split in ("train2017", "val2017"):
        data = json.loads((folder / "annotations" / f"instances_{split}.json").read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in data["categories"]}
        files = {p["id"]: f"{split}/{p['file_name']}" for p in data["images"]}
        for file in files.values():
            pictures[file] = []
        for a in data["annotations"]:
            x, y, w, h = a["bbox"]
            pictures[files[a["image_id"]]].append(((x, y, x + w, y + h), names[a["category_id"]] == "raise_hand"))
    return pictures


def compute_poses(folder, pictures, model):
    """Sucht die Kinder auf drei Arten: Voreinstellung von rtmlib, niedrige Schwelle, dazu Kacheln."""
    import cv2
    engine, poses = load_model(model), {}
    usual = lambda part: engine(part, score_thr=0.7)
    for i, file in enumerate(pictures, start=1):
        picture = cv2.imread(str(folder / file))
        poses[file] = {"voreinstellung": find_people(usual, picture), "schwelle": find_people(engine, picture),
                       "kacheln": find_people(engine, picture, tiles=2)}
        print(f"\r{i} von {len(pictures)} Bildern", end="", flush=True)
    print()
    return poses


def overlap(a, b):
    """Gemeinsame Fläche von zwei Rahmen, geteilt durch ihre gesamte Fläche."""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    shared = max(0, width) * max(0, height)
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def match(people, children):
    """Ordnet jedem beschrifteten Kind höchstens eine Pose zu. Gibt {Nummer des Kindes: Pose} zurück."""
    pairs = []
    for i, (points, scores) in enumerate(people):
        head, seen = points[[0, 5, 6]].mean(axis=0), points[:13][scores[:13] >= MIN_POINT]
        own = (*seen.min(axis=0), *seen.max(axis=0))
        for j, (box, _) in enumerate(children):
            if box[0] <= head[0] <= box[2] and box[1] <= head[1] <= box[3]:
                pairs.append((overlap(own, box), i, j))
    found, used = {}, set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used and j not in found:
            found[j] = people[i]
            used.add(i)
    return found


def features(points, scores):
    """Beschreibt die Haltung unabhängig davon, wo und wie groß das Kind im Bild ist."""
    middle = points[list(SHOULDERS)].mean(axis=0)
    return [*((points[:13] - middle) / body_size(points)).ravel(), *scores[:13]]


def show(name, truth, guess, missed=0):
    """missed: Meldungen von Kindern, die das Pose-Modell gar nicht gefunden hat."""
    right = int((truth & guess).sum())
    precision, recall = right / max(1, guess.sum()), right / max(1, truth.sum() + missed)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    print(f"  {name:34} Precision {precision:.2f}  Recall {recall:.2f}  F1 {f1:.2f}")


def main(folder, model="s"):
    folder, cache = Path(folder), Path("posen.pkl")
    pictures = read_labels(folder)
    if not cache.exists():
        cache.write_bytes(pickle.dumps(compute_poses(folder, pictures, model)))
    poses = pickle.loads(cache.read_bytes())

    children = sum(len(c) for c in pictures.values())
    print(f"{len(pictures)} Bilder, {children} Kinder, davon melden sich "
          f"{sum(up for c in pictures.values() for _, up in c)}")
    for way in ("voreinstellung", "schwelle", "kacheln"):
        found = sum(len(match(poses[file][way], pictures[file])) for file in pictures)
        print(f"  Kinder gefunden, {way}: {found / children:.0%}")

    rooms = {row["Bild"]: int(row["Raum"]) for row in read_table(ROOMS, ["Bild", "Raum"])}
    x, truth, room, test, strict, loose, missed = [], [], [], [], [], [], {1: 0, 2: 0, 3: 0}
    for file, labels in pictures.items():
        found = match(poses[file]["kacheln"], labels)
        for j, (_, up) in enumerate(labels):
            if j not in found:
                missed[rooms[file]] += up
                continue
            x.append(features(*found[j]))
            truth.append(up)
            room.append(rooms[file])
            test.append(file.startswith("val"))
            strict.append(hand_is_up(*found[j], "streng"))
            loose.append(hand_is_up(*found[j], "locker"))
    x, truth, room, test, strict, loose = map(np.array, (x, truth, room, test, strict, loose))

    print("\nFeste Regeln (nichts trainiert)")
    for name, guess in (("streng", strict), ("locker", loose)):
        show(name + ", alle Bilder", truth, guess, sum(missed.values()))
        for r in missed:
            show(f"{name}, Raum {r}", truth[room == r], guess[room == r], missed[r])

    from sklearn.ensemble import RandomForestClassifier
    forest = RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=0)
    print("\nTrainiertes Modell (Random Forest)")
    show("zum Vergleich: locker, Testbilder", truth[test], loose[test])
    show("vorgegebene Testbilder", truth[test], forest.fit(x[~test], truth[~test]).predict(x[test]))
    for r in missed:
        own = room == r
        show(f"Raum {r}, im Training nie gesehen", truth[own], forest.fit(x[~own], truth[~own]).predict(x[own]), missed[r])


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
