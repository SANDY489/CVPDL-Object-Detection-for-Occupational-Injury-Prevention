Environment: Python 3.8 with PyTorch 1.7.0
Requirements:
conda install pytorch==1.7.0 torchvision==0.8.0 torchaudio==0.7.0 -c pytorch
pip install Cython pycocotools scipy termcolor
pip install datasets[vision]


pip install -i https://test.pypi.org/simple/ supervision==0.3.0
pip install -q transformers
pip install -q pytorch-lightning
pip install -q roboflow
pip install -q timm

Process flow:
create json annotation through label_conversion.py
pre-process the dataset into COCO through data.py
load Conditional DETR model, install dependencies
train the model
run the inference and evaluation, run testing

How to run the code:
python train.py
python validating.py (including valid and test)