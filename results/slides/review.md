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

# Graduate version (36 pages: 24 main + backup)

## Round 1

| Slide | Issue | Fix |
|---|---|---|
| 8 | U-Net sketch labels cut off ("mall shadows", "correctio"); dots drawn as ellipses | wider canvas, equal aspect, labels inside the figure |
| 10 | "1,764 → 1,680" and "1,198 / 194 / 288" wrap into their labels | compact numbers, 30 pt for long values |
| 11 | closing line overlaps the last table row (B1 description wraps) | shorter B1 description, line moved to 6.55" |
| 13 | "PSNR inside the shadow" caption collides with the first row's numbers | caption folded into each row's label |
| 18 | "Road mIoU" header wraps | column widths rebalanced |
| 19 | bubble legend shows a missing glyph | figure regenerated ("bubble size: ms per 640×360 frame") |
| 24 | lane F1 shown with 1 decimal (72.3) while slide 18 shows 72.35 | 2 decimals on both |
| Backup | CULane "Method" column right-aligned | left-aligned |
| Notes 4 | hand-typed "largest 0.3%" | replaced with the CSV/JSON value for this box (0.07%) |
| Notes 14 | "Ours is best on every quality column" is false (A3 leads PSNR outside by 0.01 dB) | reworded |
| Notes 16 | "fewer divergent runs" not backed by a number | removed |
| Notes 17 | dark-shadow bootstrap referred to backup but was not there | bootstrap backup table added (both test sets, PSNR and SSIM) |
| Notes 19 | hand-typed "1.1 dB" | read from bootstrap.csv |
| Notes 9 | architecture figure shows widths 24/48/96/192, Ours uses 25/50/100/200 | stated in the notes |

## Round 2

| Slide | Issue | Fix |
|---|---|---|
| 4 | the real pickup's box is cut by the photo edge | photo panel widened to 9.75", text column narrowed |
| 14 | "ms" column unit not stated | footnote adds "ms per 640×360 frame" |
| 16 | test numbers on a development chart invite "did you tune on test?" | notes state every choice was made on validation |
| 17 | title "darker shadows don't [matter]" overstates (39.1 vs 42.4 dB) | "Robust to darker shadows, not to bad masks." |
| 21 | lanes number lacks its condition (our shadows) | source line under the three numbers |
| 20 | poster and video still dark | video re-rendered on light cards, new phantom panels, road-only real segment |

## Round 3

| Slide | Issue | Fix |
|---|---|---|
| 21 | labels and source line wrap | shorter labels; one-line source |

## Round 4

Full pass over all 36 pages after the round-3 fix: margins, overflow, type size (tables 14–16 pt), contrast, best values against the CSVs, method defined before use (slides 11–12 precede every result), seeds and units on every results slide. No issues found.
