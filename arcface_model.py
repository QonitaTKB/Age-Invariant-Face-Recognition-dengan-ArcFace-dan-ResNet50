
#ARCFACEHEAD-----

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ArcMarginProduct(nn.Module):
    """
    ArcFace head yang device-safe dan numerically-stable.
    Gunakan implementasi ini untuk menggantikan class ArcMarginProduct lama Anda.
    """
    def __init__(self, in_features, out_features, s=30.0, m=0.50, eps=1e-7):
        super(ArcMarginProduct, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.eps = eps

        # weight (out_features, in_features)
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        # simpan konstanta trigonometrik sebagai buffer agar ikut pindah device
        self.register_buffer('cos_m', torch.tensor(math.cos(m), dtype=torch.float32))
        self.register_buffer('sin_m', torch.tensor(math.sin(m), dtype=torch.float32))
        self.register_buffer('th', torch.tensor(math.cos(math.pi - m), dtype=torch.float32))
        self.register_buffer('mm', torch.tensor(math.sin(math.pi - m) * m, dtype=torch.float32))

    def forward(self, input, label):
        # input: (B, D) - diasumsikan sudah di-normalize di model
        # label: (B,)

        # normalisasi bobot (baris = class)
        normalized_weight = F.normalize(self.weight, p=2, dim=1)  # (out_features, D)

        # cosine similarity: (B, out_features)
        cosine = F.linear(F.normalize(input, p=2, dim=1), normalized_weight)

        # numerical stability: clamp
        cosine = cosine.clamp(-1.0 + self.eps, 1.0 - self.eps)

        # sin = sqrt(1 - cos^2)
        sine = torch.sqrt(torch.clamp(1.0 - cosine * cosine, min=0.0))

        # phi = cos(theta + m)
        phi = cosine * self.cos_m - sine * self.sin_m

        # apabila cosine <= th gunakan cosine - mm (paper trick)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # one-hot encode target
        one_hot = torch.zeros_like(cosine, device=input.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1.0)

        # gabungkan: untuk kelas target gunakan phi, selainnya gunakan cosine
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)

        # skala
        output = output * self.s

        return output
    
#MODELARCFACERESNET50-----

import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class ArcFaceResNet50(nn.Module):
    def __init__(self, num_classes=100, pretrained=True, freeze_until_layer=2):
        super().__init__()
        self.backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.embedding = nn.Linear(in_features, 512)

        # TAMBAHAN
        self.dropout = nn.Dropout(0.4)

        self.arc_margin = ArcMarginProduct(512, num_classes)

    def forward(self, x, labels=None):
        features = self.backbone(x)

        embeddings = self.embedding(features)

        # TAMBAHAN
        embeddings = self.dropout(embeddings)

        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1
        )

        if labels is not None:
            logits = self.arc_margin(embeddings, labels)
            return logits, embeddings

        return embeddings

