import torch
import torch.nn as nn
import torchvision.models as models
from transformers import AutoModel
from config import *

class MultiModalModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Image encoder
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.image_encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.img_fc = nn.Linear(512, 256)

        # Text encoder
        self.text_encoder = AutoModel.from_pretrained(TEXT_MODEL)
        self.text_fc = nn.Linear(768, 256)

        # Cross attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=4,
            batch_first=True
        )

        # Gated fusion
        self.gate = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Sigmoid()
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, image, text):
        # Image features
        img_feat = self.image_encoder(image)
        img_feat = img_feat.view(img_feat.size(0), -1)
        img_feat = self.img_fc(img_feat)

        # Text features
        text_out = self.text_encoder(**text)
        text_feat = text_out.last_hidden_state[:, 0, :]
        text_feat = self.text_fc(text_feat)

        # Add sequence dim
        img_feat = img_feat.unsqueeze(1)
        text_feat = text_feat.unsqueeze(1)

        # Attention
        attn_out, _ = self.cross_attn(
            query=text_feat,
            key=img_feat,
            value=img_feat
        )

        # Fusion
        combined = torch.cat([attn_out, text_feat], dim=-1)
        gate = self.gate(combined)
        fused = gate * attn_out + (1 - gate) * text_feat
        fused = fused.squeeze(1)

        return self.classifier(fused)