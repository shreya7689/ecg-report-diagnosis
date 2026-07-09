import os
import torch
from torch.utils.data import Dataset
from PIL import Image

class ECGTextDataset(Dataset):
    def __init__(self, df, img_dir, tokenizer, transform):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.img_dir, row["ecg_image"])

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Missing image: {img_path}")

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        text = str(row["text_report"])

        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )

        encoding = {k: v.squeeze(0) for k, v in encoding.items()}

        label = torch.tensor(row["label"], dtype=torch.long)

        return image, encoding, label