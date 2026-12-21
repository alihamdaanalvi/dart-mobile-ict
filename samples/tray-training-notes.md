# Training the DART detector

The original training run produced parts.pt. The mobile backend uses its exported ONNX weights. The detector returns boxes for bolts, nuts and washers. Python checks the outline of each detected part.

## Sources

* Manikantan R Nair, [Images of mechanical parts (Bolt, Nut, Washer, Pin)](https://www.kaggle.com/datasets/manikantanrnair/images-of-mechanical-parts-boltnut-washerpin). Kaggle lists Open Database and Database Contents licenses. The original archive has 7,616 single-part PNG renders. DART uses the bolt, nut and washer folders, leaving out locating pins. The archive is available separately from Kaggle.
* [Ultralytics YOLOv8n](https://docs.ultralytics.com/models/yolov8), initialized with the official [COCO checkpoint from release v8.3.0](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt). See the [Ultralytics repository](https://github.com/ultralytics/ultralytics) and the local [AGPL-3.0 license](../server/backend/AGPL-3.0.txt).

## How the scenes were made

The source images have class names but no bounding boxes. In each class, `prepare.py` groups the eight views of each part by removing the final view number from the filename. Of the 238 sorted part IDs per class, the first 190 supply training views, the next 24 supply validation views and the final 24 supply test views.

The script randomly flips, rotates, scales and places individual renders on white or light gray backgrounds. It crops the nonwhite outline and records each placed rectangle. The objects have separate boxes. Each label row stores a class number followed by the center coordinates, width and height as fractions of the image dimensions. The class numbers are 0 for bolt, 1 for nut and 2 for washer.

| Split | Scenes generated | Boxes generated | Use |
| --- | ---: | ---: | --- |
| Training | 160 | 579 | Fit weights |
| Validation | 24 | 85 | Select a checkpoint |
| Test | 36 | 135 | Score 34 scenes with 124 boxes after duplicate checks |

Different part numbers can share identical render files. The script records SHA-256 hashes in `data/sources.json`. Four distinct washer files appear in both training and validation. Treat validation scores as development results. No test render matched a training render by file hash. One washer render also used in validation appears in test images 020 and 028, so the evaluation excludes both scenes before scoring. Similar-looking parts can still occur across groups.

