import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    """Hızlı eğitim için basit bir CNN Backbone"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
    def forward(self, x):
        # 32x32 -> 16x16
        x = self.pool(F.relu(self.conv1(x)))
        # 16x16 -> 8x8
        x = self.pool(F.relu(self.conv2(x)))
        # 8x8 -> 4x4
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1) # Flatten: 128 * 4 * 4 = 2048
        return x

class CRAModel(nn.Module):
    def __init__(self, num_classes=20):
        super(CRAModel, self).__init__()
        self.backbone = SimpleCNN()
        feature_dim = 2048 
        
        # 1. Classifier Head (Classification Loss için)
        self.classifier = nn.Linear(feature_dim, num_classes)
        
        # 2. Projection Head (CRA Loss için)
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 128)
        )

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        
        proj = self.projection(features)
        proj = F.normalize(proj, dim=1) # Contrastive Loss için normalizasyon şart
        
        return logits, proj