# DART Mobile ICT

DART counts bolts, nuts and washers in a tray, checks their outlines for visible damage, and identifies the type of a single part. The Android app uses MIT App Inventor. The Python service uses the saved models to analyze images. Start with [How we built it](HOW-WE-BUILT-IT.md) for the viva walkthrough.

## Find the files

| Folder | What it contains |
|---|---|
| [app/](app/) | Editable MIT App Inventor source in DARTMobileICT.aia. build_app.py recreates that file from the saved Designer and Blocks settings. The [built Android installer](app/DARTMobileICT.apk) is available in this folder and in GitHub. |
| [server/api/](server/api/) | dart.py receives the uploaded image, calls the appropriate analysis and formats the reply as text. |
| [server/backend/](server/backend/) | runtime_models.py runs YOLO and DINOv2. tray_input.py prepares regular trays. inspection.py counts each detection. edges.py and washers.py check visible outlines. |
| [server/backend/models/](server/backend/models/) | Saved ONNX networks in numbered pieces, their checksums and heads.npz, the Eduardo-trained part classifier. |
| [training/](training/) | prepare.py builds the tray image and label pairs. train.py fits YOLO. dart-eduardo-train.py fits the single-photo classifier. The folder also holds starting and saved YOLO weights, the Eduardo split, and the original build notes and measurements. |
| [training/data/](training/data/) | Actual Nair tray image/label pairs for training, validation and testing. Open images/train/000.jpg and labels/train/000.txt together. eduardo-images/ beside this folder contains the local processed photos and is excluded from Git. |
| [samples/](samples/) | Sample images for your phone, including normal trays, damaged trays, five large grids and a known single bolt. The answer key for Tray 01 and the saved grid results are included. |

## GitHub and Vercel

The [private GitHub repository](https://github.com/alihamdaanalvi/dart-mobile-ict) contains this project folder and is connected to [the Vercel project](https://vercel.com/alihamdaanalvi-7557s-projects/dart-mobile-ict). In Vercel, the **Root Directory is server** and the framework preset is **Other**. That makes Vercel build the API, dependencies and saved weights. The Android source, training material and demo pictures stay available in GitHub outside the deployed root.

The production address is https://dart-mobile-ict.vercel.app. Open the address followed by /api/dart to check that the service is reachable. Both buttons send a POST to that address with mode=tray or mode=photo. A browser GET just checks the endpoint. Testing an actual image requires a POST.

## MIT App Inventor

1. Open [DARTMobileICT in MIT App Inventor](https://ai2a.appinventor.mit.edu/#18221892). To set it up on another account, import [DARTMobileICT.aia](app/DARTMobileICT.aia) from your computer.
2. In **Blocks**, inspect Tray.Click and Single.Click. They set the same HTTPS address with different modes, send the selected image using Web.PostFile, and show a status while waiting. Web.GotText displays the text result. The timeout and error blocks restore the buttons and report the problem.
3. Install [DARTMobileICT.apk](app/DARTMobileICT.apk) on Android, or rebuild with **Build → Android App (.apk)**. The installed app uses internet access and does not require Companion to run.

## Test the app

| File | Button | Expected reply |
|---|---|---|
| [Tray-01.png](samples/Tray-01.png) | Count and inspect a tray | 6 parts, CLEAR. Two of each type. |
| [Tray-16.png](samples/Tray-16.png) | Count and inspect a tray | 6 parts, REVIEW. One flag for each type. |
| [Single-Bolt-T08.png](samples/Single-Bolt-T08.png) | Identify one part | BOLT. Photo mode checks part type only. |

Choosing a picture shows the preview. Tap a check button to start the upload. A JPG, PNG or WebP under 4 MB works for these tests. If no result appears, check the screen message and try Tray-01. A first request can take longer while the service loads the model.

To test the same request from PowerShell, run this from the project folder.

```powershell
curl.exe -H "Content-Type: application/octet-stream" --data-binary "@samples/Tray-16.png" "https://dart-mobile-ict.vercel.app/api/dart?mode=tray"
```

For a local test with Python 3.12, install server/requirements.txt and run `python -m flask --app api.dart run` from server/. Send the same upload to `http://127.0.0.1:5000/api/dart?mode=tray`.

## Data sources

The tray detector was trained on scenes assembled from [Nair's Kaggle mechanical parts renders](https://www.kaggle.com/datasets/manikantanrnair/images-of-mechanical-parts-boltnut-washerpin). The single-photo classifier uses [Eduardo Sardinha's Fasteners dataset](https://www.kaggle.com/datasets/eduardosardinha/fasteners?select=fixadores) on top of the fixed [DINOv2 encoder](https://github.com/facebookresearch/dinov2). The single bolt sample is T08 from the Eduardo holdout, credited in training/eduardo-split.csv. The local and live Vercel APIs returned the expected result on all three samples above. MIT App Inventor built the Android installer. The APK contains both production URLs. An Android device test remains to be done. The app reports visible flags for trays. Single-photo mode predicts the type.
