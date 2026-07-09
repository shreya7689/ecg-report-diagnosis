import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from dataset import ECGTextDataset
from model import MultiModalModel
from config import *
from metrics import compute_metrics

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using:", device)


# LOAD DATA

df = pd.read_csv("data/reports.csv")

le = LabelEncoder()
df["label"] = le.fit_transform(df["label"])

print("\nDataset Distribution:")
print(df["label"].value_counts())


# SPLIT

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)


# TOKENIZER + TRANSFORM

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)

train_dataset = ECGTextDataset(train_df, IMG_DIR, tokenizer, transform)
val_dataset = ECGTextDataset(val_df, IMG_DIR, tokenizer, transform)


# CLASS WEIGHTS

train_labels = train_df["label"].values

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.arange(NUM_CLASSES),
    y=train_labels
)

class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

print("\nClass Weights:", class_weights)


# FOCAL LOSS

class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = torch.nn.functional.cross_entropy(
            logits, targets, weight=self.alpha, reduction='none'
        )
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()

criterion = FocalLoss(alpha=class_weights)


# SAMPLER 

class_counts = np.bincount(train_labels)
weights = 1. / class_counts
sample_weights = weights[train_labels]

sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler
)

val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)


# MODEL

model = MultiModalModel().to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)


# TRAIN LOOP

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [train]")
    for img, text, label in progress_bar:
        img = img.to(device)
        label = label.to(device)
        text = {k: v.to(device) for k, v in text.items()}

        out = model(img, text)
        loss = criterion(out, label)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix(loss=loss.item())

    # VALIDATION
    model.eval()
    Y, P = [], []

    with torch.no_grad():
        for img, text, label in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [val]"):
            img = img.to(device)
            label = label.to(device)
            text = {k: v.to(device) for k, v in text.items()}

            out = model(img, text)

            Y.append(label.cpu())
            P.append(out.cpu())

    Y = torch.cat(Y)
    P = torch.cat(P)

    acc, f1, auc = compute_metrics(Y, P)

    print(f"\nEpoch {epoch+1}")
    print(f"Loss: {total_loss/len(train_loader):.4f}")
    print(f"Acc: {acc:.4f}  F1: {f1:.4f}  AUC: {auc:.4f}")

torch.save(model.state_dict(), "model.pt")
print("\nModel saved!")