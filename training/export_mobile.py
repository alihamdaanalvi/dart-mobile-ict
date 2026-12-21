import sys
from pathlib import Path
import torch, copy
from ultralytics import YOLO
sys.path.insert(0,'DART')
from real.photo import encoder,features
target=Path('DART-work/mobile_weights')
target.mkdir(exist_ok=True)
torch.set_num_threads(3)
model=YOLO("DART/models/parts.pt").model.float().eval().fuse()
head=model.model[-1]
print(model.names)
head.export=True
head.format='onnx'
head.dynamic=False
x=torch.zeros((1,3,320,320))
with torch.no_grad():
 print(model(x).shape)
torch.onnx.export(model,x,target/'tray.onnx',input_names=['image'],output_names=['boxes'],opset_version=17,dynamo=False)
class Photo(torch.nn.Module):
 def forward(self,x):
    return features(x).mean(0)
encoder()
x=torch.zeros(2,3,224,224)
torch.onnx.export(Photo(),x,target/'photo.onnx',input_names=['image'],output_names=['embedding'],opset_version=17,dynamo=False)
for fn in target.glob('*.onnx'):print(fn,fn.stat().st_size)
