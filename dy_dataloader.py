from torch.utils.data import Dataset
import csv
import os
import cv2
import torch
import numpy as np

class CustomDataset(Dataset):
    def __init__(self, meta_file: str, transform=None):
        self.base_dir = os.path.dirname(meta_file)
        self.image_seq = []
        self.transform = transform
        if meta_file and os.path.exists(meta_file):
            with open(meta_file, 'r') as f:
                reader = csv.reader(f)
                next(reader, None)                 # skip header
                for row in reader:
                    self.image_seq.append(row[0])
        print(f"Loaded {len(self.image_seq)} image paths from {os.path.basename(meta_file)}")

    def __len__(self):
        return len(self.image_seq)

    def __getitem__(self, idx):
        img_path  = os.path.join(self.base_dir, "images", f"{self.image_seq[idx]}.png")
        mask_path = os.path.join(self.base_dir, "masks",  f"{self.image_seq[idx]}.png")

        image = cv2.imread(img_path, cv2.IMREAD_COLOR)      # BGR
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)      # RGB
        mask  = cv2.imread(mask_path, cv2.IMREAD_COLOR)[:,:,1]  # green channel
        mask  = (mask > 0).astype(np.uint8)

        if self.transform:
            aug = self.transform(image=image, mask=mask)
            image = aug['image']                 # already contiguous float tensor
            mask  = aug['mask'].clone().unsqueeze(0).float()  # <- clone!
        else:
            image = torch.from_numpy(image).permute(2,0,1).float()/255.0
            image = (image - 0.5)/0.5
            mask  = torch.from_numpy(mask).unsqueeze(0).float()

        return image, mask