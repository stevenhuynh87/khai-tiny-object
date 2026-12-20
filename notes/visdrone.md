# VisDrone2019-DET reading note

- Zhu et al., *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI, DOI [10.1109/TPAMI.2021.3119563](https://doi.org/10.1109/TPAMI.2021.3119563). Official source: [VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset).
- VisDrone is an aerial image/video benchmark collected by the AISKYEYE team, spanning different viewpoints, densities, lighting conditions, and urban/rural scenes.
- Sprint 03 uses still-image VisDrone2019-DET train (6,471 images) and val (548 images); test data remain untouched.
- Ground-truth rows have eight fields: `left,top,width,height,score,class,truncation,occlusion`; XYWH coordinates are absolute image pixels.
- Score 1 denotes evaluable GT; score-zero rows are ignored. Official category 0 is an ignored region; category 11 is others, outside the ten-class protocol.
- Foreground IDs 1–10: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.
- The converter keeps category 0, category 11, and score-zero rows separate from valid positives, retains truncation/occlusion metadata, and records malformed boxes.
- The [official evaluation toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit) includes region filtering and ignore matching; plain COCOeval cannot infer these from the project-specific `ignored_annotations` field.
- **Limitations:** high density, occlusion, truncation, changes in viewpoint and illumination, and very small boxes make localization difficult. Original-resolution size histograms do not describe what a detector sees after resizing. A 30-image sample is useful QA, not proof that every annotation is correct.
- **Research relevance:** stratify object sizes before and after the proposed 640/800-px resize; use the same data/evaluation protocol across baseline and high-resolution feature experiments. The size-specific APt proposal and exact evaluator remain subject to Sprint 05 review.
- **License:** the [official data-protection page](https://aiskyeye.com/data-protection/) describes CC BY-NC-SA 3.0 for VisDrone2021; direct applicability to VisDrone2019-DET is not independently confirmed. No source images or QA montage are committed.
