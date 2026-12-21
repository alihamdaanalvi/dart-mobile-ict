"""Stateless DART endpoint for MIT App Inventor. Accept raw image bytes."""
from pathlib import Path
from io import BytesIO
import sys
import time
from collections import deque
from threading import Lock

import cv2
import numpy as np
from flask import Flask, request, Response
from PIL import Image, ImageOps

base = Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/"backend"))
from inspection import inspect
from tray_input import prepare_tray
from runtime_models import detect, describe

app = Flask("dart",static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 4*1024*1024
gate = Lock()
recent = deque()


def message(text,code=200):
    return Response(text,status=code,mimetype="text/plain",
                    headers={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"})


def decode(data):
    with Image.open(BytesIO(data),formats=["JPEG","PNG","WEBP"]) as image:
        if min(image.size)<48 or image.width*image.height>20000000:
            raise ValueError()
        image = ImageOps.exif_transpose(image)
        image.thumbnail((2400,2400))
        rgba = image.convert("RGBA")
        white = Image.new("RGB",image.size,"white")
        white.paste(rgba,mask=rgba.getchannel("A"))
        return cv2.cvtColor(np.asarray(white),cv2.COLOR_RGB2BGR)


@app.errorhandler(413)
def too_large(error):
    return message("Image too large. Choose a JPG or PNG below 4 MB.",413)


@app.route("/",defaults={"path":""},methods=["GET","POST"])
@app.route("/<path:path>",methods=["GET","POST"])
def check(path):
    if request.method=="GET":
        return message("DART Mobile ICT is online. Select a tray or a single part in the app.")
    mode = request.args.get("mode") or path.rsplit("/",1)[-1]
    if mode not in ("photo","tray"):
        return message("Choose either the single part or tray option.",400)
    if not gate.acquire(blocking=False):
        return message("Another image is processing. Try again in a moment.",429)
    try:
        now = time.monotonic()
        while recent and recent[0]<now-60:
            recent.popleft()
        if len(recent)>=35:
            return message("Too many images this minute. Wait and try again.",429)
        recent.append(now)
        try:
            image = decode(request.get_data(cache=False))
        except (Image.DecompressionBombError,ValueError,OSError,SyntaxError):
            return message("Choose a JPG, PNG or WebP from 48 pixels to 20 megapixels.",400)
        try:
            if mode=="photo":
                part = describe(image)
                return message(part.upper() + "\nSingle photo checks part type only.")
            tray = prepare_tray(image)
            detections = detect(tray)
            counts, damage, unclear = inspect(tray, detections)
            total = sum(counts.values())
            if total == 0:
                return message("No parts found. Try a clearer image on a light background.")

            verdict = "REVIEW" if sum(damage.values()) or unclear else "CLEAR"
            lines = [f"{total} parts  /  {verdict}"]
            for name, count in counts.items():
                lines.append(f"{name.title()}s: {count}    Flagged: {damage[name]}")
            lines.append(f"Unclear: {unclear}")
            return message("\n".join(lines))
        except Exception as error:
            print("Model error",mode,type(error).__name__,flush=True)
            return message("The model could not finish. Retry with a smaller image.",503)
    finally:
        gate.release()
