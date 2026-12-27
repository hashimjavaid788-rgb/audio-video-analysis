# Unterrichtsanalyse

Ein Python-Programm, das Unterrichtsvideos auswertet. Es schreibt auf, wer wann was gesagt hat, erkennt gehobene Hände und misst, wie lange es nach einer Frage bis zur ersten Meldung dauert.

Ich wollte etwas, das auf meinem eigenen Laptop läuft. Deshalb wird kein Video ins Internet hochgeladen.

![Ergebnis im Browser: links das Video, rechts das Protokoll mit Zeiten und Sprechern](beispiel/Bericht.png)

Das Ergebnis öffnet man im Browser. Klickt man auf eine Zeit, spielt das Video genau diese Stelle ab. Falsche Wörter und Namen kann man dort gleich korrigieren. Dieselben Daten gibt es auch als Excel- und CSV-Datei und als Untertitel (`.srt`).

![Links das Video, rechts das verpixelte Kontrollvideo](beispiel/Vorschau.gif)

Im Kontrollvideo sieht man, was das Programm erkannt hat. Die Personen heißen dort nur P1, P2 und so weiter.

## Ausprobieren

```
pip install -r requirements.txt
python pipeline.py beispiel/Unterricht.mp4
```

Danach `Ergebnisse/Unterricht/Bericht.html` öffnen. Beim ersten Start werden die Modelle heruntergeladen, das sind ungefähr 1,7 GB. Wer lieber mit Jupyter arbeitet, nimmt `Unterrichtsanalyse.ipynb`. Dort kann man auch ein eigenes Video eintragen.

### Test mit echten Stimmen

Das Demovideo hat nur Computerstimmen. Ich hätte gern eine echte deutsche Unterrichtsstunde genommen, habe aber keine gefunden, die man veröffentlichen darf. Auf solchen Videos sieht man meistens Schüler, deshalb bekommen sie nur Lehrkräfte oder Forschende.

Als Ersatz gibt es eine Minute aus einem englischen Lehrfilm von 1947, [Maintaining Classroom Discipline](https://archive.org/details/Maintain1947). Der Lehrer stellt zwei Fragen, und die Klasse antwortet. Der Film liegt nicht hier, ein kleines Skript lädt ihn herunter:

```
python beispiel/lehrfilm.py
python pipeline.py lehrfilm.mp4 --sprache en
```

### Einstellungen

Alle Einstellungen zeigt `python pipeline.py --help`. Für einen Rechner mit NVIDIA-Karte gibt es `--profil server` mit größeren Modellen. Dafür braucht man CUDA 12, cuDNN 9 und `onnxruntime-gpu` statt `onnxruntime`. Selbst testen konnte ich das noch nicht.

## So funktioniert es

1. [Whisper](https://github.com/SYSTRAN/faster-whisper) macht aus dem Ton Text, mit Start und Ende von jedem Wort.
2. [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) schätzt, welche Stimme gerade redet.
3. [RTMO](https://github.com/Tau-J/rtmlib) sucht in jedem Bild die Personen und 17 Punkte an ihrem Körper. Ist ein Handgelenk über den Augen, zählt das als Meldung.
4. Am Ende kommt beides zusammen: Wann war die Frage zu Ende, und wann ging die erste Hand hoch?

Jeder Schritt ist eine eigene Datei in `steps/`. In `checks/` wird nachgezählt, wie viele Fehler drin sind.

Wer möchte, kann die Sätze noch von einem lokalen Sprachmodell in Kategorien wie „Frage“ oder „Erklärung“ einteilen lassen. Dafür braucht man [Ollama](https://ollama.com) und die Option `--llm gemma3:4b`.

## Ergebnisse auf meinem Laptop

Ryzen 7, 16 GB RAM, Windows 11, gerechnet nur auf dem Prozessor:

| | Demovideo (33 s) | Testvideo von mir (66 s) |
|---|---|---|
| Rechenzeit | 51 s | 109 s |
| Meldungen gefunden | 1 von 1 | 2 von 2 |
| Falsche Wörter | 6 von 70 | nicht gezählt |
| Redezeit bei der richtigen Person | 95 % | nur eine Stimme |

Im Demovideo wird aus „innen hohl“ zum Beispiel „in den Hohl“, und „Ja, bitte“ fehlt ganz. Auf einem anderen Rechner können es ein, zwei Fehler mehr oder weniger sein. Die 95 % habe ich vor der letzten Änderung gemessen. Im Notebook sieht man den neuen Stand, dort sind es 100 %.

Beide Videos sind einfach: wenige Leute, gutes Licht, kaum Lärm. In einer echten Klasse klappt es schlechter. Auf Fotos aus echten Klassenzimmern findet die Regel für gehobene Hände nur 9 % der Meldungen, weil viele Kinder den Ellenbogen auf dem Tisch lassen. Mehr dazu steht in [`experiment/`](experiment/README.md).

## Was unterwegs schiefging

- Am Ende meines Testvideos standen plötzlich Sätze wie „Ich mache distress also“. Wenn Whisper etwas nicht versteht, rät es irgendwann nur noch. Jetzt steht an solchen Stellen „(unverständlich)“.
- In meinem Video fängt der Ton 0,6 Sekunden später an als das Bild. Dadurch passten die Zeiten nicht. Das wird jetzt ausgeglichen.
- Whisper lässt das erste Wort eines Satzes oft zu früh anfangen. Dann stand es bei der falschen Person, und die Wartezeit stimmte nicht. Jetzt beginnt eine Zeile erst, wenn die Stimme wirklich zu hören ist.
- Sehr kurze Wörter wie „ich“ sind verloren gegangen, weil Whisper ihnen manchmal die Länge 0 gibt.

## Was noch nicht gut geht

- Reden viele durcheinander, zum Beispiel bei einer Gruppenarbeit, kann Whisper immer noch Sätze erfinden. Das Transkript muss also immer jemand prüfen.
- Als Frage zählt nur, was mit einem Fragezeichen endet.
- Das Programm weiß nicht, ob „Sprecher 2“ und „P1“ dieselbe Person sind.
- Wird jemand verdeckt, kann eine Meldung fehlen oder doppelt zählen.

## Datenschutz

Videos von anderen Personen nur mit deren Einwilligung benutzen und nicht hier hochladen. Das Kontrollvideo ist verpixelt, aber `Bericht.html` zeigt das Original. Gesichter, Gefühle oder Aufmerksamkeit wertet das Programm nicht aus.

## Tests

```
pip install pytest openpyxl
python -m pytest
```

## Über das Projekt

Das ist ein privates Projekt, es sind keine Daten aus der Uni drin. Angefangen hat es mit einem kleinen Skript, das nur den Ton ausgewertet hat. Der Code ist mit Hilfe von ChatGPT und Claude entstanden.

Das Demovideo ist [`classroom.mp4`](https://github.com/intel-iot-devkit/sample-videos) von Intel ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Das Original hat keinen Ton. Hier ist es verkleinert und hat einen erfundenen deutschen Dialog, gesprochen von den Computerstimmen von [Piper](https://github.com/rhasspy/piper).

Hashim Javaid, Informatikstudent an der Bergischen Universität Wuppertal
