# Dataset sources and preparation

## VisDrone2019-DET

- Official project/download page: <https://github.com/VisDrone/VisDrone-Dataset>
- Official image-detection toolkit and annotation protocol:
  <https://github.com/VisDrone/VisDrone2018-DET-toolkit>
- The official page provides Google Drive links for the 1.44 GB train archive
  and 0.07 GB validation archive. `scripts/download_visdrone.sh` downloads only
  these splits; it does not fetch test data.
- The train Google Drive link was quota-limited, so the raw train ZIP was
  retrieved from the [Ultralytics assets release](https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip).
  Its size is 1,549,875,511 bytes and its locally computed SHA-256 is
  `86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84`.
  This matches the Hugging Face LFS checksum for the same raw archive; extraction
  produced 6,471 images and 6,471 annotation files.
- The public official README does not specify a dataset license. The toolkit
  describes itself as research-purpose code and the data are distributed via
  the challenge website. Treat the data as non-redistributable until the
  provider confirms terms; do not claim a permissive license.
- Citation: Zhu et al., “Detection and Tracking Meet Drones Challenge,” IEEE
  TPAMI, 2021, DOI <https://doi.org/10.1109/TPAMI.2021.3119563>.

### Mapping and annotation policy

Official ground-truth rows contain eight comma-separated integers:
`bbox_left,bbox_top,bbox_width,bbox_height,score,category,truncation,occlusion`.
Boxes use absolute pixel XYWH coordinates from the top-left. The standard
detector classes keep official IDs 1–10: pedestrian, people, bicycle, car, van,
truck, tricycle, awning-tricycle, bus, motor. Category 0 (ignored regions),
category 11 (others), and any score-zero row are saved in the custom
`ignored_annotations` array, never treated as positive classes. Malformed,
out-of-image, or non-positive boxes are recorded in `invalid_annotations` and
excluded from positive/ignored target lists. Truncation and occlusion metadata
are retained. The dataloader exposes ignored boxes separately.

### Measured split statistics

Size uses geometric side length `sqrt(width * height)` in pixels, computed only
from valid positive boxes (official category 1–10 and score 1). Bins are
`<8`, `[8,16)`, `[16,32)`, and `>=32` pixels; percentages use valid positive
boxes in that split as denominator. These are project reporting bins, not
official VisDrone classes.

| Split | Images | Valid objects | Ignored | Invalid | Mean side (px) | Median side (px) | <8 px | 8–16 px | 16–32 px | >=32 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 6,471 | 343,204 | 10,343 | 3 | 36.44 | 26.08 | 18,292 (5.33%) | 70,916 (20.66%) | 118,316 (34.47%) | 135,680 (39.53%) |
| val | 548 | 38,759 | 1,410 | 0 | 29.85 | 22.80 | 2,342 (6.04%) | 9,608 (24.79%) | 14,625 (37.73%) | 12,184 (31.44%) |

The Hugging Face dataset card reports 343,205 train objects. This converter
counts 343,204 valid positives because it excludes a category-4, score-1 box
with zero height (`9999985_00000_d_0000020.jpg`, annotation line 12). The other
two invalid train rows are zero-height category-0 ignored regions. All three
are recorded rather than silently counted; train and val have no missing label
files. The CSV contains exact counts, percentages, and geometric-side summaries.

`scripts/dataset_stats.py` writes the compact `results/visdrone_stats.csv`.
The full COCO JSON files and this run's conversion report remain in the
resource workspace, outside Git; the report records ignored, invalid, and
missing-label counts.

## AI-TOD

Sprint 03 does not read or modify AI-TOD files. Background and citation are in
[`notes/aitod.md`](../notes/aitod.md); AI-TOD-v2 remains reserved for Sprint 06.
