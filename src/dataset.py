import torch
from torch.utils.data import Dataset
import h5py
import numpy as np

class CamelyonFeatureDataset(Dataset):
    def __init__(self, h5_file):
        self.h5 = h5py.File(h5_file, "r")
        self.slides = list(self.h5.keys())

    def __len__(self):
        return len(self.slides)

    def __getitem__(self, idx):
        slide_id = self.slides[idx]
        features = torch.tensor(self.h5[slide_id]["features"][:], dtype=torch.float32)
        label = torch.tensor(self.h5[slide_id].attrs["label"], dtype=torch.long)
        return features, label