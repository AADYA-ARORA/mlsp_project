# Story deck review log

Each round: build `scripts/make_story_deck.py`, convert to PDF with LibreOffice, render every page, look at each slide.

## Round 1

| Slide | Issue | Fix |
|---|---|---|
| 2 | "!!" bubble collides with the headline ("shadows") | bubble moved between the car and the wall in car_scared.png |
| 3 | "10–20 mph" wraps; "mph" runs into the next fact | unit set as a smaller run on the same line; quote enlarged and centred vertically in its column |
| 6 | the corner illustration's road band is cut off mid-slide | road drawn as a rounded segment in car_thinking.png |
| 12 | "1,680" overlaps the first arrow; arrows of unequal length | stages re-spaced to measured widths; equal arrows |
| 13, 14 | column headers about 14–16 pt on the slide: too small for the back of the room | grid headers 110 px |
| 16 | step labels and dead-end labels about 14 pt on the slide | journey redrawn on a smaller canvas (larger relative type) |
| 17 | "+13.2 dB" wraps; "dB" collides with "over ShadowFormer" | unit as a smaller run; bar labels enlarged |
| 19 | the three before→after numbers almost touch | numbers 48 pt, columns re-spaced |
| 20 | tree canopy runs into "scared anymore." | headline moved left, clear of the tree |
| 22 | "real-world" hyphen-breaks across lines | explicit line break |
| Backup | text columns right-aligned (YOLOP "Image", CULane "Method") | text columns left-aligned, numbers right-aligned |

## Round 2

| Slide | Issue | Fix |
|---|---|---|
| 12 | Arrows sit unevenly; second arrow touches the "3" | Stage x 0.6 / 5.95 / 8.8, arrows 4.65→5.65 and 7.0→8.45 |
| 16 | Step labels "+ clipping, warm-up, 50k" and "+ more shadow types" crowd each other | Renamed "Training fixes" / "More shadow types" (details in notes) |
| 17 | Bar labels start at 0.3", inside the 0.6" margin | Chart placed at the 0.6" margin, width 8.2" |
| 21 | About 30 words, over the ~15-word budget | Three short lines; "+13.2 dB" with unit |
| Others | Round-1 fixes verified (2, 3, 6, 13/14, 19, 20, 22, backup tables) | none |

## Round 3

| Slide | Issue | Fix |
|---|---|---|
| 12 | Arrows still uneven (1.0" vs 1.45") and the second starts too close to the "3" | Both arrows 1.0"; gaps 0.25–0.3" on each side; stages at 0.6 / 5.85 / 8.25 |
| Others | Full pass over all 30 pages: margins, overflow, contrast, numbers against the CSVs, car consistency | none |

## Round 4

Full pass after the round-3 fix (slide 12 re-checked at full size; all other pages unchanged since the round-3 pass). No issues found.
