import json
import cv2
import os
import pytorch_lightning as pl
#from main import Detr
import torch
from transformers import AutoImageProcessor, ConditionalDetrForObjectDetection, AutoModelForObjectDetection

class Detr(pl.LightningModule):

    def __init__(self, lr, lr_backbone, weight_decay):
        super().__init__()
        self.model = ConditionalDetrForObjectDetection.from_pretrained(
            pretrained_model_name_or_path=CHECKPOINT, 
            num_labels=17,
            ignore_mismatched_sizes=True
        )
        
        self.lr = lr
        self.lr_backbone = lr_backbone
        self.weight_decay = weight_decay

    def forward(self, pixel_values, pixel_mask):
        return self.model(pixel_values=pixel_values, pixel_mask=pixel_mask)

    def common_step(self, batch, batch_idx):
        pixel_values = batch["pixel_values"]
        pixel_mask = batch["pixel_mask"]
        labels = [{k: v.to(self.device) for k, v in t.items()} for t in batch["labels"]]

        outputs = self.model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)

        loss = outputs.loss
        loss_dict = outputs.loss_dict

        return loss, loss_dict

    def training_step(self, batch, batch_idx):
        loss, loss_dict = self.common_step(batch, batch_idx)     
        self.log("training_loss", loss)
        for k,v in loss_dict.items():
            self.log("train_" + k, v.item())

        return loss

    def validation_step(self, batch, batch_idx):
        loss, loss_dict = self.common_step(batch, batch_idx)     
        self.log("validation/loss", loss)
        for k, v in loss_dict.items():
            self.log("validation_" + k, v.item())
            
        return loss

    def configure_optimizers(self):
        # DETR authors decided to use different learning rate for backbone
        # you can learn more about it here: 
        # - https://github.com/facebookresearch/detr/blob/3af9fa878e73b6894ce3596450a8d9b89d918ca9/main.py#L22-L23
        # - https://github.com/facebookresearch/detr/blob/3af9fa878e73b6894ce3596450a8d9b89d918ca9/main.py#L131-L139
        param_dicts = [
            {
                "params": [p for n, p in self.named_parameters() if "backbone" not in n and p.requires_grad]},
            {
                "params": [p for n, p in self.named_parameters() if "backbone" in n and p.requires_grad],
                "lr": self.lr_backbone,
            },
        ]
        return torch.optim.AdamW(param_dicts, lr=self.lr, weight_decay=self.weight_decay)


DEVICE = torch.device('cuda:0')
MODEL_PATH = "/project/aimm/sandycch/CVPDL2024/cvpdl_hw1/checkpoints/conditional-detr-epoch=29-training_loss=1.00-validation_loss=1.15.ckpt"
# MODEL_PATH = "/project/aimm/sandycch/CVPDL2024/cvpdl_hw1/checkpoints/1conditional-detr-epoch=09-training_loss=0.91-validation_loss=1.21.ckpt"
CHECKPOINT = 'microsoft/conditional-detr-resnet-50'
# MODEL_PATH = CHECKPOINT
CONFIDENCE_TRESHOLD = 0.2
IOU_TRESHOLD = 0.5
#processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
#model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
image_processor = AutoImageProcessor.from_pretrained(CHECKPOINT)
# model = Detr(lr=1e-4, lr_backbone=1e-5, weight_decay=1e-4) # orig
# model = Detr.load_from_checkpoint(MODEL_PATH,lr=1e-4, lr_backbone=1e-5, weight_decay=1e-4)
model = Detr.load_from_checkpoint(MODEL_PATH,lr=3e-5, lr_backbone=1e-5, weight_decay=1e-4)
# model = AutoModelForObjectDetection.from_pretrained(CHECKPOINT)
model.to(DEVICE)
# root = "./mini_valid/images/"
root = "./test/images/"
# output_json = "mini_prediction_epoch29.json"
output_json = "test_prediction_epoch29_thres2.json"
all_results = {}
for image_name in os.listdir(root):
    if not image_name.endswith(".jpeg"):
        continue
    
    image_path = os.path.join(root, image_name)
    image = cv2.imread(image_path)

    if image is None:
        print(f"Failed to load image: {image_name}")
        continue

    with torch.no_grad():
        inputs = image_processor(images=image, return_tensors='pt').to(DEVICE)
        outputs = model(**inputs)
        
        target_sizes = torch.tensor([image.shape[:2]]).to(DEVICE)
        # target_sizes = torch.tensor([image.size[::-1]])
        results = image_processor.post_process_object_detection(
            outputs=outputs, 
            threshold=CONFIDENCE_TRESHOLD, 
            target_sizes=target_sizes
        )[0]

        boxes = results['boxes'].tolist()  
        labels = results['labels'].tolist()

        # Store the results for the current image
        all_results[image_name] = {
            "boxes": boxes,
            "labels": labels
        }

# Save all results to the JSON file
with open(output_json, 'w') as f:
    json.dump(all_results, f, indent=4)

print(f"Detection results saved to {output_json}")