# Example selection for the story deck

Ours = A2 at 50k iterations (results/final_selection.json), seed 0 outputs. Real frames: mask-robust Ours + SILT mask.

## phantom_before_after.png

Rule: hard-shadow test set (darker shadows); YOLOP (conf 0.25) reports at least one phantom box on the shadowed input and none on Ours (phantom = detection with IoU < 0.3 to every ground-truth vehicle and > 50% of its box in shadow).
Images satisfying the rule: baeb1657-6169cccd, b28cb5d3-c4758dfd, b3064012-5a01e51a. Picked **baeb1657-6169cccd** (the phantom sits clearly inside a long pole shadow; in the other two it is a small box among parked cars).

## grid_synthetic.png

Rule (original test set, exact mask): shadow > 4% of the image; the largest connected region covers > 70% of the mask; Ours inside-shadow PSNR above the test median (42.60 dB). Then 1 vehicle, 1 pole/overpass and 2 tree shadows, picked by eye among the images that pass.

| Row | Stem | Type | Ours PSNR_in (dB) |
|---|---|---|---|
| 1 | c767ad39-1c9a5ce2 | vehicle | 43.18 |
| 2 | c90b5398-63556b1c | pole | 45.89 |
| 3 | c0f978fa-0651fdd0 | tree | 47.12 |
| 4 | b2694461-db4f4470 | tree | 49.19 |

Only one vehicle shadow passes the rule (c767ad39-1c9a5ce2).

## grid_real.png

CULane shadow test frames (300-frame list) where the SILT shadow map visually follows the road shadows, picked by eye from the frames ranked by SILT mask area. These frames are illustrations, not a performance claim (on the 300-frame list Ours-real lowers lane F1).

- driver_100_30frame/05251459_0427.MP4/00600.jpg
- driver_100_30frame/05251459_0427.MP4/03300.jpg
- driver_100_30frame/05251520_0434.MP4/03240.jpg

## roads_1..4.jpg

CULane shadow-split frames with large, obvious shadows (tree avenue, overpass, wall/building, van + trees), full resolution, unmodified:

- roads_1.jpg: driver_193_90frame/06051129_0637.MP4/04590.jpg
- roads_2.jpg: driver_193_90frame/06050900_0592.MP4/05220.jpg
- roads_3.jpg: driver_100_30frame/05250510_0307.MP4/00420.jpg
- roads_4.jpg: driver_100_30frame/05251520_0434.MP4/01110.jpg

## why_fourier.png

Image c767ad39-1c9a5ce2; rule: over the 4 grid_synthetic images, the 32x32 window (stride 8) fully inside the shadow core (mask >= 0.95) with the largest pixel standard deviation in the clean image. Window top-left (y, x) = (248, 344). Grayscale, log(1+|F|), shared colour scale.
Mean |phase difference| to clean: shadowed 0.080 rad, ours 0.089 rad; mean |log-amplitude difference| to clean: shadowed 0.130, ours 0.022.

# Graduate version (story_figures2.py)

## phantom_in.png / phantom_ours.png (slides 4 and 21, demo)

Same image as before, **baeb1657-6169cccd** (dark-shadow test set), with boxes under 20 px hidden (the phantom is always drawn) and a 2.5x zoom inset with a red ring.
The target rule (phantom on the road inside the shadow, larger than 1% of the image, present on the input and absent on Ours) has no match: on the dark-shadow test set no phantom box covers more than 1% of the image or sits on the road surface.
Kept the most visible phantom that is absent in all three Ours seeds; its box covers 0.07% of the image (figures2_info.json). The speaker notes state this.

## grid_zoom.png (slide 13)

The first three rows of grid_synthetic (vehicle, pole, tree), same rule. Zoomed crop under Input, Ours and Ground truth: a fixed-size window centred on the largest shadow region.

## typical_rows.jpg / hardest_rows.jpg (backup)

Typical: the test images at the 20th / 40th / 60th / 80th percentile of Ours (seed 0) PSNR inside the shadow. Hardest: the three lowest. No choice by eye.

## grid_real2.png and the demo's real segment

Road-restricted SILT masks (scripts/road_masks.py: SILT x dilated YOLOP drivable area, minus vehicle boxes and the car's hood). Rule in real_picks.json. Model: mask-robust Ours. Illustrations only; the removal on real frames is partial.
