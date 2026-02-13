"""
PyTorch Dataset for ICU stay time-series data.

Groups tabular data by stay ID and yields (features, outcomes) tensor
pairs suitable for sequence models.
"""

import torch
from torch.utils.data import Dataset, DataLoader

class ICUDataset(Dataset):
    def __init__(self, data, features, outcomes, unique_stay_id='visit_occurrence_id'):
        self.data = data
        self.vo_ids = data[unique_stay_id].unique()
        self.features = features
        self.outcomes = outcomes
        self.unique_stay_id = unique_stay_id
    
    def __len__(self):
        return len(self.vo_ids)

    def __getitem__(self, idx):
        visit_id = self.vo_ids[idx]
        patient_data = self.data[self.data[self.unique_stay_id] == visit_id]
        sequence = patient_data[self.features].values
        labels = patient_data[self.outcomes].values

        return torch.tensor(sequence, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)
