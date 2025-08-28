import torch
import torch.nn as nn
from transformers import ViTModel

class ViTClassifier(nn.Module):
    def __init__(self, num_classes=4, backbone="google/vit-base-patch16-224-in21k"):
        super().__init__()
        self.vit = ViTModel.from_pretrained(backbone)
        self.classifier = nn.Linear(self.vit.config.hidden_size, num_classes)

    def features(self, x):
        out = self.vit(x)
        return out.last_hidden_state[:, 0]

    def forward(self, x):
        feat = self.features(x)
        return self.classifier(feat)
