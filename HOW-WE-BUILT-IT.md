# How we built DART Mobile

CS117 Group 08 · Viva walkthrough

DART takes an image of bolts, nuts or washers and reports what it sees. The phone app handles the image picker and results. A Python service on Vercel does the image analysis.

```text
Build time: find images → prepare labels → train and test → upload saved models
Demo time:  choose image in MIT App Inventor → send to Vercel → show the reply
```

## 1. Choose the two datasets

| Dataset | What it is used for |
|---|---|
| [Manikantan R Nair’s mechanical parts](https://www.kaggle.com/datasets/manikantanrnair/images-of-mechanical-parts-boltnut-washerpin) | **Tray mode.** We took computer-rendered bolts, nuts and washers, skipped the pins, and arranged the pictures into trays. The script knew where it placed each object, so it wrote the part name and the box around it for training YOLO. |
| [Eduardo Sardinha’s Fasteners](https://www.kaggle.com/datasets/eduardosardinha/fasteners?select=fixadores) | **Single-photo mode.** We used 48 labeled pictures, 16 per type. The model learns to name the main object in one image. We used 36 pictures to fit the classifier and kept 12 aside, four per type, to test it. |

A computer render is a picture made from a digital model. The Nair renders were used to build the tray scenes. The Eduardo images are used individually. Each one teaches the single-photo classifier the name of the main fastener.

The selected Eduardo images are all labeled visually intact. The revised single-photo mode reports the **part type only**. Tray mode still flags suspicious outlines using its separate image checks. The other data sources from the earlier single-photo experiment are outside this version.

The exact filenames and split are in the [Eduardo image list](training/eduardo-split.csv). The generated trays and grids are demo inputs with known answers.

## 2. Convert the pictures into labeled examples

A training example is **a picture plus its answer key**. We already had the pictures. What we added depended on what we wanted the model to learn.

### Nair renders · teach the model where every part is

1. **Start with individual parts.** Each source render shows one fastener. Its source folder tells the script the part type. Before making trays, the script groups different views of the same part and assigns the groups to training, validation or testing. Training teaches the model, validation helps choose a saved version during development, and testing checks the chosen version on held-aside examples.
2. **Make a tray picture.** The preparation script takes out the background around each part, changes the size or angle, and places several parts on a white or light gray canvas.
3. **Write the answer key as the tray is made.** The script knows the type of each placed part and exactly where it pasted it. It records a **bounding box**, which is a rectangle around the part. One tray picture can have several boxes. The picture and its label file use the same number.

### Open the first saved training pair

| What you want to see | Where to open it |
|---|---|
| First tray picture used for training | [images/train/000.jpg](training/data/images/train/000.jpg) |
| Its answer key | [labels/train/000.txt](training/data/labels/train/000.txt) |
| Second training pair | [001.jpg](training/data/images/train/001.jpg) and [001.txt](training/data/labels/train/001.txt) |
| First demo picture for the phone | [Tray-01.png](samples/Tray-01.png). Its separate reference is [Tray-01-answer.json](samples/Tray-01-answer.json). Its file name belongs to the demo set. |
| Python that makes the training pairs | [DART/training/prepare.py](training/prepare.py). Start at `make_scene()` for the placing and labeling, then `prepare()` for saving both files. |
| Settings that tell YOLO where to find the pairs | [data.yaml](training/data/data.yaml). [train.py](training/train.py) passes this file to YOLO. |

The first training label file really contains these five lines.

```text
1 0.7000000 0.8656250 0.1625000 0.1562500
2 0.1390625 0.2843750 0.1781250 0.1562500
2 0.3281250 0.5953125 0.2125000 0.2656250
2 0.7593750 0.3906250 0.2062500 0.2500000
1 0.4640625 0.2671875 0.3593750 0.3781250
```

Each line is one placed part. The first number is the type. DART uses **0 for bolt, 1 for nut and 2 for washer**. This picture has two nuts and three washers. The other four numbers give the box centre from the left, its centre from the top, its width and its height, all as fractions of the image size. The first line puts a nut near the bottom-right. Its centre is 70% of the way across and roughly 87% of the way down.

In `make_scene()`, the script picks a part at random, gives it a size and tries to find free space on a 320 × 320 background. It pastes the part only after it finds a spot that avoids the existing boxes. The code then records the part type and the position it just used. This is how the script knows the correct answer before any model sees the image.

**Where 579 came from.** Count the nonblank lines across all 160 `.txt` files in [labels/train](training/data/labels/train/). There are **191 bolt rows + 199 nut rows + 189 washer rows = 579 part boxes**. For example, `000.txt` adds five to that total, while `001.txt` adds one. The count is of parts placed in the training scenes. The script can reuse source renders when building different scenes. Validation, test and demo files are outside this total.

While training, YOLO compares its guesses against those boxes. During a demo the phone sends the image file. The service makes its own predictions from the image.

### Eduardo pictures · teach the model the name of one part

These images already show individual fasteners and are organized by type. We keep them as separate pictures. The answer key for each image is just one word, such as `bolt`, `nut` or `washer`. We record it in a CSV table alongside the filename and whether the picture is for training or testing. This task uses one label for the whole picture, so it needs no box coordinates.

| Example source path | What goes in the answer column |
|---|---|
| `fixadores/parafuso/parafuso_11.png` | `bolt` |
| A selected picture from `fixadores/porca/` | `nut` |
| A selected washer picture | `washer` |

From 48 Eduardo images, **36 go into training** and **12 stay aside for testing**, with four test images per type. When we test, the classifier sees each held-aside picture and chooses a name. We then compare its guess with the name saved in the CSV.

**What to say in the viva.** “For the tray model, we arranged individual renders into trays and automatically wrote a box and name for every part we placed. For the one-photo model, we kept each Eduardo picture separate and gave it a single label from its original folder.”

[Tray preparation notes](samples/tray-training-notes.md) · [Eduardo image list](training/eduardo-split.csv)

## 3. Train the two models and save them

The two modes learn in different ways. For a tray, the job is to find and name several objects. For one close-up picture, the job is to give the entire picture one part name.

### Tray mode · teach YOLO to find and name each part

1. **Start with a model that already recognises visual patterns.** The training script opens `yolov8n.pt`, a small pretrained YOLO model. It already has useful settings for recognising things like edges and shapes. We adjust it for our three part types. This is called *fine-tuning*.
2. **Show it the trays and the answer keys from Step 2.** The script points YOLO to `data.yaml`, which lists the image folders and the three class names. YOLO looks at a few tray images at a time, guesses where the parts are and what they are, then compares the guesses with the matching label files. A box in the wrong place, a wrong part name or a missed part contributes to the training error.
3. **Adjust the model and repeat.** The training library changes the model settings to reduce that error. We set it to make **12 passes through the training set** on the CPU, with **eight scenes at a time**. One pass is called an *epoch*. The separate validation trays help choose which saved version to keep.
4. **Save the trained detector.** YOLO writes its best checkpoint to `best.pt`. The packaged `parts.pt` is an identical copy of that checkpoint. It has the trained settings needed to predict boxes and names.

| What to open | File |
|---|---|
| Starting YOLO model | [yolov8n.pt](training/yolov8n.pt) |
| Training script | [DART/training/train.py](training/train.py). Look for `YOLO("yolov8n.pt")` and `model.train(...)`. |
| Input settings | [data.yaml](training/data/data.yaml) |
| Saved training output | [best.pt](training/best.pt) |
| Saved detector in the original project | [DART/models/parts.pt](../DART/models/parts.pt) |
| Hosted model format | `tray.onnx`. The server copy stores it as numbered pieces beginning with [tray.000](server/backend/models/tray.000). |

### Single-photo mode · DINOv2 describes the picture

1. [The training script](training/dart-eduardo-train.py) runs the existing DINOv2 encoder on the 36 labeled Eduardo photos. DINOv2 turns each picture into a list of numbers describing what it sees. Its own settings stay fixed.
2. The script fits a small classifier that learns which descriptions go with **bolt**, **nut** or **washer**. It saves the classifier's settings in [heads.npz](server/backend/models/heads.npz). The 12 photos set aside for testing are used to check its guesses after fitting.
3. When you upload a picture, [runtime_models.py](server/backend/runtime_models.py) runs `photo_features()` to get the DINOv2 description. Then `describe()` loads `heads.npz`, gives each of the three names a score and returns the highest one.

```text
Training   labeled pictures → DINOv2 descriptions → fit classifier → save heads.npz
App use    new picture      → DINOv2 description  → use heads.npz  → part name
```

The revised single-photo classifier is in the local Mobile Core copy. The revised app calls the endpoint described in the README.

### Which code names the parts in a tray?

[runtime_models.py](server/backend/runtime_models.py) uses `detect_tile()` to run the saved YOLO model. The model gives each possible box three scores, in bolt, nut, washer order. Python drops weak boxes and overlapping duplicates. At the line containing `LABELS[selected[i,4:].argmax()]`, `argmax()` finds the position of the highest score and `LABELS` turns that position into a name. With example scores `[0.10, 0.82, 0.08]`, position 1 wins, so the label is `nut`. This happens once per retained box. The next step, `inspect()`, counts the names and checks the shapes.

## 4. Write the Python that counts and flags parts

For **tray mode**, Python opens the image and prepares it for the detector. A crowded regular grid can be split into smaller groups so the tiny parts stay visible. YOLO finds the parts. Then ordinary Python and OpenCV take over.

1. Read each box and its part name.
2. Add one to the count for that name.
3. Crop around the box and inspect that part’s outline. A washer normally has a hole. Its check looks for a break in the outer ring. Bolt and nut checks look for suspicious cuts or gaps in the outline.
4. Add damaged and unclear findings to their own tallies. A flagged washer still counts as a washer.
5. Return **REVIEW** when there are damage flags or unclear findings, or **CLEAR** when all detected parts pass the checks. An empty detection gets a message asking for a clearer image.

For example, a bolt, an intact washer and a damaged washer produce **3 parts**, **2 washers** and **1 washer flagged**. The revised single-photo mode returns one part type.

The counting loop is in [inspection.py](server/backend/inspection.py). The code that prepares the displayed result is in [dart.py](server/api/dart.py).

### File checklist for Steps 1–4

This covers the files worth opening for the two-dataset version. In everyday use, the server runs the six Python files in the last table and loads the saved models. The other files help you build or explain the project.

#### Dataset preparation, training and testing

| File | What it has and what it does |
|---|---|
| [prepare.py](training/prepare.py) | Code that arranges Nair renders into tray pictures and saves the matching box labels. |
| [000.jpg](training/data/images/train/000.jpg) and [000.txt](training/data/labels/train/000.txt) | One actual YOLO training pair. The JPG contains the tray. Each line of the TXT has a part number and four box measurements. |
| [data.yaml](training/data/data.yaml) | The train, validation and test image folders plus the names bolt, nut and washer. YOLO uses those paths to locate the matching labels. |
| [sources.json](training/data/sources.json) | A record of which original Nair render files were used in each generated tray. |
| [train.py](training/train.py) | Starts with pretrained YOLOv8n, points it at `data.yaml`, runs training and saves checkpoints. |
| [args.yaml](training/evidence/yolo-args.yaml) and [results.csv](training/evidence/yolo-results.csv) | The settings and the per-epoch training and validation measurements from the YOLO run. |
| [eduardo-split.csv](training/eduardo-split.csv) | The 48 single-photo examples with their source, part name, and training or test assignment. [T01.png](training/eduardo-images/T01.png) is one local image from this set. |
| [dart-eduardo-train.py](training/dart-eduardo-train.py) | The fitting script for the Eduardo-only classifier. It uses DINOv2 to get features, fits three part scores and saves `heads.npz`. It also writes outputs, so open it for study. |
| [eduardo-results.csv](training/evidence/eduardo-results.csv) and [grids.csv](samples/grid-results.csv) | The YOLO test script, the Eduardo held-out photo predictions, and the five-grid checks. |

#### Saved models and export

| File | What it has and what it does |
|---|---|
| [yolov8n.pt](training/yolov8n.pt) | The pretrained YOLO model used as the starting point. |
| [best.pt](training/best.pt) and `parts.pt` in the earlier project | The trained checkpoint chosen using validation. These two files contain the same saved detector. |
| [export_mobile.py](training/export_mobile.py) | The script that exports the trained YOLO detector and the fixed DINOv2 encoder into ONNX files. |
| `tray.onnx` | The trained YOLO detector in the format used by the server. It produces boxes and part scores. |
| `photo.onnx` | The DINOv2 encoder in the server format. It turns a single photo into feature numbers. This is the other ONNX file needed by the two-mode app. |
| [heads.npz](server/backend/models/heads.npz) | The fitted Eduardo classifier's feature averages, weights and starting scores. These turn the DINOv2 features into three part scores. |
| [Server models folder](server/backend/models/) | The same ONNX models are stored as numbered pieces such as `tray.000` and `photo.000`. The `.sha256` files let the loader check that the reassembled model is intact. |

#### What runs when a photo comes in

| File | What it has and what it does |
|---|---|
| [dart.py](server/api/dart.py) | The entry point. It reads the incoming file bytes, opens the image, chooses the tray or single-photo branch and formats the text reply. |
| [tray_input.py](server/backend/tray_input.py) | Prepares trays and can split a regular crowded grid into smaller sections to make the parts easier to detect. It maps boxes back to the correct positions in the tray. |
| [runtime_models.py](server/backend/runtime_models.py) | Loads and runs the saved models. `detect_tile()` converts tray model outputs to boxes and names. `photo_features()` gets DINOv2 features and `describe()` picks the highest-scoring name. |
| [inspection.py](server/backend/inspection.py) | Loops through tray detections, counts parts, crops each one and sends the crop to its damage check. It returns the counts and the damaged or unclear tallies. |
| [edges.py](server/backend/edges.py) | Uses OpenCV to find bolt and nut outlines and looks for cuts, gaps or separated pieces. |
| [washers.py](server/backend/washers.py) | Uses OpenCV to estimate a washer's rim and compare the measured edge with the expected oval. |
| [requirements.txt](server/requirements.txt) | The Python package list for the server, including OpenCV and ONNX Runtime. |

For the viva, the best code walkthrough is **prepare.py → train.py → runtime_models.py → inspection.py**. Then show how `dart.py` calls these pieces. MIT App Inventor and the hosting setup come in later steps.

## 5. Put the image analysis online

The app needed a place to run Python while the laptop was off. We exported the saved models to **ONNX**, a format the server can load to make predictions, and deployed the Python service and weights to **Vercel**. The service accepts an image upload and returns plain text. The phone chooses which route to use by sending either `mode=tray` or `mode=photo` in the address.

The six Python files in server/ contain the two-dataset version. The README identifies the endpoint used by the revised app. The mobile route uses Vercel to run calculations and return a result. Firebase was set up for the separate local application’s history feature.

## 6. Set up MIT App Inventor

The editable project is [DARTMobile.aia](app/DARTMobileICT.aia). A build script assembled the original screen settings and blocks into that file, then the project was imported into MIT App Inventor and built into an Android APK.

**Designer** holds the app components. The ImagePicker opens the gallery. The Image component shows the selected picture. Two buttons choose tray or single-photo mode. A Label shows the result. The Web, Notifier and Clock components handle the upload, messages and time limits.

**Blocks** say when those components should act.

| Event | What happens |
|---|---|
| `Pick.AfterPicking` | Copy the selected file path into the preview. Choosing a picture alone just updates the screen. |
| `Tray.Click` and `Single.Click` | Check that a file was chosen, set the matching server address and show a progress dialog. Call `Server.PostFile(Pick.Selection)` to upload the file itself. Disable the buttons during the request. |
| `Server.GotText` | Re-enable the controls. If the server reply has status 200, show the text it sent. A 200 can display **REVIEW** because it means the request succeeded. |
| Timeout, Clock and screen error events | Dismiss the progress dialog, re-enable the controls and tell the user what to try. |

To show this in the viva, open Designer, point out the components, switch to Blocks and trace `Tray.Click` → `PostFile` → `GotText`. To run the finished app, install the APK built from this project on Android. It uses the internet and opens like a normal app after installation.

## 7. Test it and explain a mistake

Start with [Tray-16](samples/Tray-16.png). Select it and tap **Count and inspect a tray**. The saved run counted six parts, two of each type, and flagged one in each type.

On the five generated grids, the detector found 100 parts in each grid and got **487 of 500 part names right**. On Grid 4 it found all 100 objects but called eight washers nuts. The total count and the part types can be right or wrong independently. The revised single-photo classifier got **12 of 12** part types right on held-out images from Eduardo’s dataset. This is a small test within one dataset.

[Grid results](samples/grid-results.csv) · [Single-photo results](training/evidence/eduardo-results.csv)

### A short answer for the viva

> We took individual bolt, nut and washer renders from Kaggle and arranged them into labeled tray pictures. We used those pictures to train a detector to find each part. Python counts the boxes and checks the outlines for visible damage. We hosted that analysis on Vercel. In MIT App Inventor, the phone sends the selected image when you tap a button and shows the result when the server replies. We trained a separate classifier to name one part using Eduardo Sardinha’s pictures.

