import os
import torchvision
from transformers import ConditionalDetrImageProcessor, ConditionalDetrForObjectDetection
from tqdm import tqdm
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
from torch.utils.data import DataLoader

# settings
ANNOTATION_FILE_NAME = "_annotations.coco.json"
TRAIN_DIRECTORY = os.path.join("./train/images")
VAL_DIRECTORY = os.path.join("./valid/images")
# TEST_DIRECTORY = os.path.join("./test")

image_processor = ConditionalDetrImageProcessor.from_pretrained('microsoft/conditional-detr-resnet-50')

class CocoDetection(torchvision.datasets.CocoDetection):
    def __init__(
        self, 
        image_directory_path: str, 
        image_processor, 
        train: bool = True
    ):
        annotation_file_path = os.path.join(image_directory_path, ANNOTATION_FILE_NAME)
        super(CocoDetection, self).__init__(image_directory_path, annotation_file_path)
        self.image_processor = image_processor

    def __getitem__(self, idx):
        images, annotations = super(CocoDetection, self).__getitem__(idx)        
        image_id = self.ids[idx]
        annotations = {'image_id': image_id, 'annotations': annotations}
        encoding = self.image_processor(images=images, annotations=annotations, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze()
        target = encoding["labels"][0]

        return pixel_values, target


TRAIN_DATASET = CocoDetection(
    image_directory_path=TRAIN_DIRECTORY, 
    image_processor=image_processor, 
    train=True)

VAL_DATASET = CocoDetection(
    image_directory_path=VAL_DIRECTORY, 
    image_processor=image_processor, 
    train=False)

# TEST_DATASET = CocoDetection(
#     image_directory_path=TEST_DIRECTORY, 
#     image_processor=image_processor, 
#     train=False)


print("Number of training examples:", len(TRAIN_DATASET))
print("Number of validation examples:", len(VAL_DATASET))
# print("Number of test examples:", len(TEST_DATASET))


def collate_fn(batch):
    # DETR authors employ various image sizes during training, making it not possible 
    # to directly batch together images. Hence they pad the images to the biggest 
    # resolution in a given batch, and create a corresponding binary pixel_mask 
    # which indicates which pixels are real/which are padding
    pixel_values = [item[0] for item in batch]
    encoding = image_processor.pad(pixel_values, return_tensors="pt")
    labels = [item[1] for item in batch]
    return {
        'pixel_values': encoding['pixel_values'],
        'pixel_mask': encoding['pixel_mask'],
        'labels': labels
    }

TRAIN_DATALOADER = DataLoader(dataset=TRAIN_DATASET, collate_fn=collate_fn, batch_size=8, shuffle=True, pin_memory=True, num_workers=4)
VAL_DATALOADER = DataLoader(dataset=VAL_DATASET, collate_fn=collate_fn, batch_size=8, pin_memory=True, num_workers=4)
# TEST_DATALOADER = DataLoader(dataset=TEST_DATASET, collate_fn=collate_fn, batch_size=4)
print("dataloader complete.")

class ConditionalDetrModel(pl.LightningModule):
    def __init__(self, lr, lr_backbone, weight_decay, num_labels, checkpoint):
        super().__init__()
        # Directly initialize the model from the transformers library
        self.model = ConditionalDetrForObjectDetection.from_pretrained(
            pretrained_model_name_or_path=checkpoint,
            num_labels=num_labels,
            ignore_mismatched_sizes=True  # Allows for custom datasets with different label sizes
        )
        
        self.lr = lr
        self.lr_backbone = lr_backbone
        self.weight_decay = weight_decay

    def forward(self, pixel_values, pixel_mask):
        return self.model(pixel_values=pixel_values, pixel_mask=pixel_mask)

    def training_step(self, batch, batch_idx):
        pixel_values = batch["pixel_values"]
        pixel_mask = batch["pixel_mask"]
        labels = [{k: v.to(self.device) for k, v in t.items()} for t in batch["labels"]]

        outputs = self.model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)

        loss = outputs.loss
        loss_dict = outputs.loss_dict

        # Log losses
        self.log("training_loss", loss)
        for k, v in loss_dict.items():
            self.log("train_" + k, v.item())

        return loss

    def validation_step(self, batch, batch_idx):
        pixel_values = batch["pixel_values"]
        pixel_mask = batch["pixel_mask"]
        labels = [{k: v.to(self.device) for k, v in t.items()} for t in batch["labels"]]

        outputs = self.model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)

        loss = outputs.loss
        loss_dict = outputs.loss_dict

        # Log validation losses
        self.log("validation_loss", loss)
        for k, v in loss_dict.items():
            self.log("validation_" + k, v.item())

        return loss

    def configure_optimizers(self):
        # Configure optimizers for different learning rates (one for backbone and one for others)
        param_dicts = [
            {
                "params": [p for n, p in self.named_parameters() if "backbone" not in n and p.requires_grad]
            },
            {
                "params": [p for n, p in self.named_parameters() if "backbone" in n and p.requires_grad],
                "lr": self.lr_backbone,
            },
        ]
        return torch.optim.AdamW(param_dicts, lr=self.lr, weight_decay=self.weight_decay)

# Initialize model and optimizer directly
id2label = {0: "Person", 
            1: "Ear", 
            2: "Earmuffs", 
            3: "Face", 
            4: "Face-guard", 
            5: "Face-mask-medical", 
            6: "Foot",
            7: "Tools", 
            8: "Glasses", 
            9: "Gloves", 
            10: "Helmet", 
            11: "Hands", 
            12: "Head", 
            13: "Medical-suit", 
            14: "Shoes", 
            15: "Safety-suit", 
            16: "Safety-vest"}
# Your dataset's class labels
num_labels = len(id2label)

# Instantiate the model
model = ConditionalDetrModel(
    lr=3e-5,
    lr_backbone=1e-5,
    weight_decay=1e-4,
    num_labels=num_labels,
    checkpoint="microsoft/conditional-detr-resnet-50"
)

checkpoint_callback = ModelCheckpoint(
    dirpath='./checkpoints',                  # Directory to save checkpoints
    filename='conditional-detr-{epoch:02d}-{training_loss:.2f}-{validation_loss:.2f}',  # Format of saved checkpoints
    save_top_k=30,                             # Save the top 3 checkpoints (best validation loss)
    monitor='validation_loss',                # Metric to monitor (e.g., validation loss)
    mode='min',                               # Mode 'min' because we want to minimize the loss
    save_weights_only=True,                   # Save only the model's weights
    every_n_epochs=1                          # Save a checkpoint every epoch
)
# You can now use this model in PyTorch Lightning's `Trainer` to train your model.
trainer = pl.Trainer(
    gpus=2,                     # Use 2 GPUs, adjust this to match the number of GPUs you have
    strategy='ddp',
    max_epochs=30, 
    callbacks=[checkpoint_callback],
    accumulate_grad_batches=4,
    gradient_clip_val=0.5
    )

trainer.fit(model, TRAIN_DATALOADER, VAL_DATALOADER)

# After training is complete, save the model
model.model.save_pretrained('./saved_conditional_detr_model')
# Save the image processor (if you need it for inference later)
image_processor.save_pretrained('./saved_conditional_detr_model')

best_model_path = checkpoint_callback.best_model_path
print(f"The best model checkpoint is saved at: {best_model_path}")
