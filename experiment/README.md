# Zwei Tests

Das Demovideo sagt wenig darüber, was in einer richtigen Klasse passiert. Deshalb gibt es hier zwei zusätzliche Tests. Gerechnet hat sie Claude für mich, nicht mein Laptop. Mit den Skripten hier kann man sie wiederholen.

## Fotos aus echten Klassenzimmern

`classroom_pictures.py` benutzt [400 beschriftete Bilder](https://github.com/CCNUZFW/Student-behavior-detection-system) aus China ([Wang et al. 2023](https://doi.org/10.3390/systems11070372)). Darauf sind 8083 Kinder markiert, 684 melden sich. Die Bilder liegen nicht hier, weil echte Kinder darauf zu sehen sind.

Werden die Kinder überhaupt gefunden?

| Einstellung | Gefunden |
|---|---|
| Voreinstellung von rtmlib (Schwelle 0,7) | 2 % |
| Schwelle 0,1 | 79 % |
| Schwelle 0,1, Bild in vier Ausschnitte geteilt (`--kacheln 2`) | 99 % |

Und die gehobenen Hände?

| Regel | Precision | Recall |
|---|---|---|
| `streng`: Handgelenk über den Augen | 85 % | 9 % |
| `locker`: Unterarm zeigt nach oben, Hand über der Schulter | 60 % | 40 % |

Precision heißt: so viele der erkannten Meldungen stimmen. Recall heißt: so viele der echten Meldungen werden gefunden. `streng` verpasst viel, weil sich die Kinder in einem der Räume mit dem Ellenbogen auf dem Tisch melden. `locker` hält dafür auch Schreiben oder einen aufgestützten Kopf für eine Meldung. Voreingestellt ist `streng`, denn falsche Meldungen würden die Wartezeiten verfälschen.

Außerdem wurde ein Random Forest mit den Körperpunkten trainiert (F1-Wert, 1 wäre perfekt):

| Getestet mit | `locker` | Random Forest |
|---|---|---|
| vorgegebenen Testbildern | 0,49 | 0,62 |
| Raum 1, vorher nie gesehen | 0,46 | 0,15 |
| Raum 2, vorher nie gesehen | 0,36 | 0,33 |
| Raum 3, vorher nie gesehen | 0,60 | 0,42 |

Auf den Testbildern sieht das trainierte Modell besser aus. Die stammen aber aus denselben Räumen wie die Trainingsbilder. In einem neuen Raum ist die einfache Regel besser, deshalb benutzt das Programm die Regel. In einer Studie mit 36 echten Unterrichtsstunden kommt ein trainiertes Modell auf 0,76 ([Bühler et al. 2023](https://doi.org/10.1007/978-3-031-36272-9_9)). Von dort sind auch die Grenzen von 4 Sekunden und 1 Sekunde in `steps/hands.py`.

## Leise Stimmen

Wer weit weg vom Mikrofon sitzt, ist schlecht zu verstehen. Das Programm macht leise Stellen deshalb vorher lauter. `volume.py` vergleicht das mit und ohne diesen Schritt. Für die schwierige Fassung sind die Stimmen leiser, dazu kommen Hall und Rauschen. Jede Zahl ist der Mittelwert aus fünf Durchläufen.

| Falsche Wörter | `small` ohne | `small` mit | `turbo` ohne | `turbo` mit |
|---|---|---|---|---|
| Demovideo, klar | 6,6 % | 8,0 % | 8,0 % | 8,0 % |
| Gespräch, klar | 6,5 % | 6,1 % | 6,1 % | 6,6 % |
| Demovideo, schwierig | 34,6 % | 21,7 % | 26,0 % | 11,1 % |
| Gespräch, schwierig | 26,7 % | 13,4 % | 23,1 % | 8,6 % |

Bei klaren Aufnahmen bringt es fast nichts, bei schwierigen mit `turbo` weniger als halb so viele Fehler.
