import torch
import torch.nn as nn
import torch.nn.functional as F

def model_init(m):
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        torch.nn.init.zeros_(m.bias)

class HDEncoder(nn.Module):
    def __init__(self, patch_size=11, hd_dim=100):
        super().__init__()
        self.hd_dim = hd_dim
        self.patch_size = patch_size
        self.input_dim = patch_size * patch_size

        # Item memory for each pixel position
        self.item_memory = nn.Parameter(torch.randn(self.input_dim, hd_dim), requires_grad=False)

        # Projection layer for image intensity
        self.intensity_proj = nn.Linear(1, hd_dim)

    def forward(self, x):
        # x: [B, 1, H, W] -> flatten to [B, H*W, 1]
        B = x.size(0)
        x = x.view(B, self.input_dim, 1)

        # Project intensities to HD space
        intensity_vecs = self.intensity_proj(x)  # [B, H*W, D]

        # Bind with item memory (element-wise multiply)
        bound_vecs = intensity_vecs * self.item_memory.unsqueeze(0)  # [B, H*W, D]

        # Aggregate using bundling (sum across spatial dim)
        hd_representation = torch.sum(bound_vecs, dim=1)  # [B, D]

        # Normalize
        hd_representation = F.normalize(hd_representation, p=2, dim=1)
        return hd_representation


class HDCBraggNN(nn.Module):
    def __init__(self, patch_size=11, hd_dim=100, fcsz=(64, 32, 16, 8)):
        super().__init__()
        self.encoder = HDEncoder(patch_size, hd_dim)

        # Fully connected layers to decode HD vector into 2D coordinate
        layers = []
        in_dim = hd_dim
        for fc in fcsz:
            layers.append(nn.Linear(in_dim, fc))
            layers.append(nn.LeakyReLU(0.01))
            in_dim = fc
        layers.append(nn.Linear(in_dim, 2))
        self.decoder = nn.Sequential(*layers)

    def forward(self, x):
        x = self.encoder(x)        # [B, D]
        out = self.decoder(x)      # [B, 2]
        return out
