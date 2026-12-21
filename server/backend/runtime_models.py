"""Run the exported tray and photo networks on one CPU, without PyTorch."""
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import cv2
import numpy as np
import onnxruntime as ort
from tray_input import find_parts

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
LABELS = ("bolt", "nut", "washer")
cv2.setNumThreads(1)


@lru_cache(maxsize=2)
def session(name):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    # Vercel deployment files are transported in numbered chunks.
    chunks = sorted(MODELS.glob(name+".[0-9][0-9][0-9]"))
    if chunks:
        model = b"".join(path.read_bytes() for path in chunks)
    else:
        model = (MODELS/(name+".onnx")).read_bytes()
    checksum = MODELS/(name+".sha256")
    if sha256(model).hexdigest() != checksum.read_text().strip():
        raise ValueError("Incomplete model")
    return ort.InferenceSession(model, sess_options=opts, providers=["CPUExecutionProvider"])


def detect_tile(image):
    h,w = image.shape[:2]
    scale = 320 / max(h,w)
    rw,rh = max(1,round(w*scale)),max(1,round(h*scale))
    left,top = (320-rw)//2, (320-rh)//2
    frame = np.full((320,320,3),114,dtype=np.uint8)
    frame[top:top+rh,left:left+rw] = cv2.resize(image,(rw,rh))
    batch = cv2.dnn.blobFromImage(frame,1/255.0,swapRB=True)
    output = session("tray").run(None,{"image":batch})[0][0].T
    keep = output[:,4:].max(axis=1) > 0.35
    selected = output[keep]
    if not len(selected):
        return []
    boxes = selected[:,:4].copy()
    boxes[:,:2] -= boxes[:,2:]/2
    scores = selected[:,4:].max(axis=1)
    indices = cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),0.35,0.5)
    found = []
    for i in indices:
        x,y,bw,bh = boxes[i]
        corners = np.array([x-left,y-top,x+bw-left,y+bh-top])/scale
        found.append(dict(label=LABELS[selected[i,4:].argmax()],confidence=float(scores[i]),
                          box=np.rint(corners.clip(0,[w,h,w,h])).astype(int).tolist()))
    return found


def detect(image):
    return find_parts(image,detect_tile)


def photo_features(image):
    # Match the color conversion, padding and test-time flip in real/photo.py.
    h,w = image.shape[:2]
    scale = 224/max(h,w)
    rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    scaled = cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    h,w = scaled.shape[:2]
    top,left = (224-h)//2,(224-w)//2
    border = np.vstack((scaled[0],scaled[-1],scaled[:,0],scaled[:,-1]))
    square = np.full((224,224,3),np.median(border,axis=0),dtype=np.uint8)
    square[top:top+h,left:left+w] = scaled
    view = square.transpose(2,0,1).astype(np.float32)/255
    batch = np.stack([view,view[:,:,::-1]])
    return session("photo").run(None, {"image": batch})[0]


def describe(image):
    vector = photo_features(image)
    with np.load(MODELS / "heads.npz", allow_pickle=False) as model:
        scores = (vector - model["center"]) @ model["weights"] + model["bias"]
    return LABELS[int(scores.argmax())]
