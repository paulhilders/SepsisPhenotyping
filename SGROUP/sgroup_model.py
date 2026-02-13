"""
SGROUP neural network architecture for ICU sepsis phenotyping.

Implements a modular encoder-predictor framework: an LSTM encoder produces
temporal representations of ICU stays, and per-outcome MLP heads generate
predictions for mortality, length-of-stay, renal replacement therapy, and
mechanical ventilation.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.utils.rnn as rnn_utils
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
import pandas as pd
import numpy as np
from tqdm.auto import tqdm

from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error
from sklearn.manifold import TSNE

from icu_dataset import ICUDataset


class ExponentialActivation(nn.Module):
    """Element-wise exponential activation, used for non-negative outputs like LOS."""

    def forward(self, input):
        return torch.exp(input)


ACTIVATION_DICT = {
    'sigmoid': nn.Sigmoid(),
    'exp': ExponentialActivation()
}


class LSTM_Encoder(nn.Module):
    """Multi-layer LSTM that encodes variable-length ICU time-series into hidden states."""

    def __init__(self, input_dim, hidden_dim, num_layers=3, device='cpu'):
        super().__init__()
        self.device = device
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        ).to(self.device)

    def forward(self, input, input_padded=False):
        input_lens = list(map(len, input))
        if not input_padded:
            input = pad_sequence(input, batch_first=True)

        input_packed = pack_padded_sequence(input, input_lens, batch_first=True, enforce_sorted=False).to(self.device)

        encoded, (ht, ct) = self.lstm(input_packed)

        output, output_lens = pad_packed_sequence(encoded, batch_first=True)

        return encoded, output, output_lens


class MLP_Predictor(nn.Module):
    """Two-layer MLP head that maps encoder hidden states to a single outcome."""

    def __init__(self, encoder_dim, output_dim, output_activation=None, device='cpu'):
        super().__init__()
        self.device = device

        intermediate_dim = encoder_dim // 2
        if output_activation is None:
            self.network = nn.Sequential(
                nn.Linear(encoder_dim, intermediate_dim),
                nn.BatchNorm1d(intermediate_dim),
                nn.ReLU(),
                nn.Linear(intermediate_dim, output_dim)
            ).to(self.device)
        else:
            self.network = nn.Sequential(
                nn.Linear(encoder_dim, intermediate_dim),
                nn.BatchNorm1d(intermediate_dim),
                nn.ReLU(),
                nn.Linear(intermediate_dim, output_dim),
                ACTIVATION_DICT[output_activation]
            ).to(self.device)

    def forward(self, input):
        input = input.to(self.device)
        batch_size, seq_len, feature_dim = input.shape
        input = input.view(-1, feature_dim)

        output = self.network(input)
        output = output.view(batch_size, seq_len, -1)

        return output


class SGROUP_Network(nn.Module):
    """Full SGROUP model: shared LSTM encoder with multiple outcome-specific prediction heads."""

    def __init__(
            self,
            input_dim,
            hidden_dim,
            encoder_class=LSTM_Encoder,
            predictor_class=MLP_Predictor,
            num_encoder_layers=3,
            output_config=[(1, None), (1, 'exp'), (1, None), (1, None)],
            device='cpu'
        ):
        super().__init__()
        self.device = device
        self.encoder = encoder_class(input_dim, hidden_dim, num_layers=num_encoder_layers, device=self.device)

        self.predictors = nn.ModuleList([
            predictor_class(hidden_dim, dim, output_activation=act, device=self.device)
            for dim, act in output_config
        ])

        self.criteria = self.initialise_criteria()

    def forward(self, input):
        encoding, output, output_lens = self.encoder(input)

        predictions = []
        for predictor in self.predictors:
            predictions.append(predictor(output))
        return encoding, output, output_lens, predictions

    def initialise_criteria(self):
        return {
            'mortality': {
                'criterion': nn.BCEWithLogitsLoss(reduction='none'),
                'weight': 1.0,
                'is_binary': True
            },
            'LOS': {
                'criterion': nn.MSELoss(reduction='none'),
                'weight': 0.001,
                'is_binary': False
            },
            'rrt': {
                'criterion': nn.BCEWithLogitsLoss(reduction='none'),
                'weight': 0.25,
                'is_binary': True
            },
            'mv': {
                'criterion': nn.BCEWithLogitsLoss(reduction='none'),
                'weight': 0.25,
                'is_binary': True
            }
        }
    
    def compute_loss(self, preds, labels, lengths):
        # Initialize lists to collect losses for each outcome
        losses = {key: [] for key in self.criteria.keys()}

        # Iterate over each sequence in the batch
        for i, length in enumerate(lengths):
            for j, (key, value) in enumerate(self.criteria.items()):

                criterion = value['criterion']
                weight = value['weight']
                pred = preds[j][i][:length].squeeze(-1)
                label = labels[i][:length, j].float().to(self.device)

                loss = criterion(pred, label).mean()
                weighted_loss = loss * weight
                losses[key].append(weighted_loss)

        # Compute the mean weighted loss for each outcome and then the overall mean loss
        mean_weighted_losses = [torch.mean(torch.stack(loss_list)) for loss_list in losses.values()]
        total_loss = torch.mean(torch.stack(mean_weighted_losses))

        return total_loss

    def initialise_result_dict(self):
        results = {}
        for j, (key, value) in enumerate(self.criteria.items()):
            if value['is_binary']:
                results[key] = {
                    'accuracy': [],
                    'labels': [],
                    'preds': []
                }
            else:
                results[key] = {
                    'mse': []
                }
        return results

    def compile_results(self, results):
        compiled_results = {}
        for j, (key, value) in enumerate(self.criteria.items()):
            metrics = results[key]
            if value['is_binary']:
                # Accuracy
                compiled_results[f'{key}_acc'] = np.mean(metrics['accuracy'])

                # AUROC
                if len(np.unique(metrics['labels'])) > 1:
                    mean_auroc = roc_auc_score(metrics['labels'], metrics['preds'])
                else:
                    mean_auroc = float('nan')

                compiled_results[f'{key}_auroc'] = np.mean(mean_auroc)
            else:
                compiled_results[f'{key}_mse'] = np.mean(metrics['mse'])

        return compiled_results

    def compute_metrics(self, preds, labels, lengths):
        results = self.initialise_result_dict()

        for i, length in enumerate(lengths):
            for j, (key, value) in enumerate(self.criteria.items()):
                valid_preds = preds[j][i][:length].squeeze(-1)
                valid_labels = labels[i][:length, j].float()

                if value['is_binary']:
                    pred_probs = torch.sigmoid(valid_preds)
                    pred_binary = (pred_probs > 0.5).float().cpu().detach().numpy().flatten()
                    labels_binary = valid_labels.cpu().numpy().flatten()

                    acc = accuracy_score(labels_binary, pred_binary)
                    results[key]['accuracy'].append(acc)

                    results[key]['preds'].extend(pred_probs.cpu().detach().numpy().flatten())
                    results[key]['labels'].extend(labels_binary)
                else:
                    mse_value = mean_squared_error(valid_labels.cpu().numpy(), valid_preds.cpu().detach().numpy())
                    results[key]['mse'].append(mse_value)
        
        return self.compile_results(results)
