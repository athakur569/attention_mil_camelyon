import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionMIL(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=128, output_dim=2):
        super(AttentionMIL, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        self.classifier = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        # x: [num_patches, input_dim]
        A = self.attention(x)                     # [num_patches, 1]
        A = torch.softmax(A, dim=0)               # attention weights
        M = torch.sum(A * x, dim=0)               # weighted sum
        out = self.classifier(M.unsqueeze(0))     # slide-level prediction
        return out, A