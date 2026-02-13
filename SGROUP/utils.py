"""
Utility functions for data loading, splitting, training, and evaluation.

Provides the end-to-end pipeline helpers used by the training script:
dataset construction, train/val/test splitting (patient-level to avoid
leakage), epoch loops, and bootstrap confidence interval estimation.
"""

import argparse
import os
import random
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import re

from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

import joblib

from experiment_config import *
from icu_dataset import *
from sgroup_model import *

PERSON_ID_DICT = {
    # 'mimiciv': 'stay_id',
    'mimiciv': 'subject_id',
    'amsterdamumcdb': 'person_id'
}

UNIQUE_ID_DICT = {
    'mimiciv': 'stay_id',
    'amsterdamumcdb': 'visit_occurrence_id'
}

def set_seeds(seed):
    """Set NumPy and PyTorch random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)

def add_outcomes(dataset, df):
    """Derive outcome columns (mortality, LOS, RRT, MV) from raw data."""
    # LOS outcome
    df['LOS_days'] = df['LOS_seconds'] / (24 * 60 * 60)
    df['time_passed_days'] = (df['window_id'] * 4) / 24
    df['LOS_remaining_days'] = df['LOS_days'] - df['time_passed_days']

    # Mortality outcome
    df['time_between_end_and_death'] = pd.to_datetime(df['death_datetime']) - pd.to_datetime(df['window_end'])
    df['90day_mortality'] = np.where(
        df['time_between_end_and_death'] < pd.Timedelta(90, unit='days'),
        1,
        0
    )

    # RRT & MV
    unique_id_col = UNIQUE_ID_DICT[dataset]
    df['rrt_outcome'] = pd.to_numeric(df['rrt_outcome']).astype(int)
    df['mv_outcome'] = pd.to_numeric(df['mv_outcome']).astype(int)
    df['rrt_next_timestep'] = df.groupby(unique_id_col).rrt_outcome.shift(-1, fill_value=0).astype(int)
    df['mv_next_timestep'] = df.groupby(unique_id_col).mv_outcome.shift(-1, fill_value=0).astype(int)

    return df

def load_data(data_path, dataset):
    """Load a dataset CSV and compute outcomes if needed."""
    df = pd.read_csv(f"{data_path}/SGroup_{dataset}_dataset.csv")
    col_remove = [col for col in df.columns if "Unnamed" in col]
    df.drop(columns=col_remove, inplace=True)

    if dataset == 'amsterdamumcdb':
        df = add_outcomes(dataset, df)

    return df


def find_last_checkpoint(args):
    """Return the path and epoch number of the latest *_final.pth checkpoint."""
    # Define the directory based on experiment label
    checkpoint_dir = f'./model_checkpoints/{args.save_folder}/'

    # Ensure the directory exists
    if not os.path.isdir(checkpoint_dir):
        print(f"Directory '{checkpoint_dir}' does not exist.")
        return None

    # Define a regex pattern to capture digits before '_final.pth'
    final_checkpoint_pattern = re.compile(r'(\d+)_final\.pth$')

    # List all files in the directory that match the final checkpoint pattern
    final_checkpoints = [
        file for file in os.listdir(checkpoint_dir)
        if final_checkpoint_pattern.search(file)
    ]

    # If no final checkpoints are found, return None
    if not final_checkpoints:
        print(f"No final checkpoint found in '{checkpoint_dir}'.")
        return None

    # Find the checkpoint with the highest epoch number
    max_epoch = -1
    latest_checkpoint_path = None

    for file in final_checkpoints:
        match = final_checkpoint_pattern.search(file)
        if match:
            epoch_number = int(match.group(1))
            if epoch_number > max_epoch:
                max_epoch = epoch_number
                latest_checkpoint_path = os.path.join(checkpoint_dir, file)

    return latest_checkpoint_path, max_epoch


def split_data(args, df, verbose=True):
    """Split data into train/val/test by patient ID to prevent leakage."""
    # Table formatting function
    def print_split_table(total_patients, train_patients, val_patients, test_patients, total_rows, train_rows, val_rows, test_rows):
        print(f"{'':<20}{'Total':<15}{'Train':<15}{'Validation':<15}{'Test':<15}")
        print("-" * 80)
        print(f"{'Patients':<20}{total_patients:<15}{train_patients} ({train_patients / total_patients * 100:.2f}%)   {val_patients} ({val_patients / total_patients * 100:.2f}%)   {test_patients} ({test_patients / total_patients * 100:.2f}%)")
        print(f"{'Rows':<20}{total_rows:<15}{train_rows} ({train_rows / total_rows * 100:.2f}%)   {val_rows} ({val_rows / total_rows * 100:.2f}%)   {test_rows} ({test_rows / total_rows * 100:.2f}%)")
        print()

    # Split on person ids instead of admission ids to avoid leakage.
    pid_col = PERSON_ID_DICT[args.dataset]
    person_ids = df[pid_col].unique().tolist()

    # Split into training and testing sets.
    train_ids, val_ids = train_test_split(person_ids, test_size=args.val_set_fraction, random_state=args.seed)
    
    # Further split train_ids into training and validation sets.
    train_ids, test_ids = train_test_split(train_ids, test_size=args.test_set_fraction / (1 - args.val_set_fraction), random_state=args.seed)

    # Separate data for training, validation, and testing datasets
    train_data = df[df[pid_col].isin(train_ids)]
    val_data = df[df[pid_col].isin(val_ids)]
    test_data = df[df[pid_col].isin(test_ids)]

    if verbose:
        # Calculate row counts
        total_rows = len(df.index.unique())
        train_rows = len(train_data.index.unique())
        val_rows = len(val_data.index.unique())
        test_rows = len(test_data.index.unique())
        print_split_table(len(person_ids), len(train_ids), len(val_ids), len(test_ids), total_rows, train_rows, val_rows, test_rows)

    return train_data, val_data, test_data


def initialise_dataset(args, train_data, val_data, test_data):
    """Create ICUDataset and DataLoader instances for each split."""
    def custom_collate_fn(batch):
        X, y = list(zip(*batch))
        return X, y

    unique_id = UNIQUE_ID_DICT[args.dataset]

    # Initialize datasets for train, validation, and test sets
    train_dataset = ICUDataset(train_data, FEATURES_INCLUDED, OUTCOMES_INCLUDED, unique_stay_id=unique_id)
    val_dataset = ICUDataset(val_data, FEATURES_INCLUDED, OUTCOMES_INCLUDED, unique_stay_id=unique_id)
    test_dataset = ICUDataset(test_data, FEATURES_INCLUDED, OUTCOMES_INCLUDED, unique_stay_id=unique_id)

    # Create data loaders for each set
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=custom_collate_fn)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)

    return train_dataset, val_dataset, test_dataset, train_dataloader, val_dataloader, test_dataloader


def train_one_epoch(model, dataloader, optimizer, device):
    """Run one training epoch; returns averaged loss and per-outcome metrics."""
    model.train()
    train_acc, train_auroc, train_mse, train_rrt_acc, train_rrt_auroc, train_mv_acc, train_mv_auroc, train_losses = [], [], [], [], [], [], [], []

    with tqdm(total=len(dataloader), desc='Training', unit='batch') as pbar:
        for X, y in dataloader:
            optimizer.zero_grad()

            encoding, output, output_lens, predictions = model(X)
            loss = model.compute_loss(predictions, y, output_lens)

            loss.backward()
            optimizer.step()

            metrics = model.compute_metrics(predictions, y, output_lens)

            train_acc.append(metrics['mortality_acc'])
            train_auroc.append(metrics['mortality_auroc'])
            train_mse.append(metrics['LOS_mse'])
            train_rrt_acc.append(metrics['rrt_acc'])
            train_rrt_auroc.append(metrics['rrt_auroc'])
            train_mv_acc.append(metrics['mv_acc'])
            train_mv_auroc.append(metrics['mv_auroc'])
            train_losses.append(loss.item())

            pbar.set_postfix(
                loss=loss.item(),
                mort_acc=metrics['mortality_acc'],
                mort_auroc=metrics['mortality_auroc'],
                los_mse=metrics['LOS_mse'],
                rrt_acc=metrics['rrt_acc'],
                rrt_auroc=metrics['rrt_auroc'],
                mv_acc=metrics['mv_acc'],
                mv_auroc=metrics['mv_auroc']
            )

            pbar.update()

    avg_loss, avg_acc, avg_auroc, avg_mse, avg_rrt_acc, avg_rrt_auroc, avg_mv_acc, avg_mv_auroc = np.mean(train_losses), np.mean(train_acc), np.mean(train_auroc), np.mean(train_mse), np.mean(train_rrt_acc), np.mean(train_rrt_auroc), np.mean(train_mv_acc), np.mean(train_mv_auroc)
    return avg_loss, avg_acc, avg_auroc, avg_mse, avg_rrt_acc, avg_rrt_auroc, avg_mv_acc, avg_mv_auroc


def validate_one_epoch(model, dataloader, device):
    """Run one validation epoch (no gradient); returns averaged loss and metrics."""
    model.eval()
    val_acc, val_auroc, val_mse, val_rrt_acc, val_rrt_auroc, val_mv_acc, val_mv_auroc, val_losses = [], [], [], [], [], [], [], []

    with torch.no_grad():
        with tqdm(total=len(dataloader), desc='Validation', unit='batch') as pbar:
            for X, y in dataloader:
                encoding, output, output_lens, predictions = model(X)
                loss = model.compute_loss(predictions, y, output_lens)

                metrics = model.compute_metrics(predictions, y, output_lens)

                val_acc.append(metrics['mortality_acc'])
                val_auroc.append(metrics['mortality_auroc'])
                val_mse.append(metrics['LOS_mse'])
                val_rrt_acc.append(metrics['rrt_acc'])
                val_rrt_auroc.append(metrics['rrt_auroc'])
                val_mv_acc.append(metrics['mv_acc'])
                val_mv_auroc.append(metrics['mv_auroc'])
                val_losses.append(loss.item())

                pbar.set_postfix(
                    loss=loss.item(),
                    mort_acc=metrics['mortality_acc'],
                    mort_auroc=metrics['mortality_auroc'],
                    los_mse=metrics['LOS_mse'],
                    rrt_acc=metrics['rrt_acc'],
                    rrt_auroc=metrics['rrt_auroc'],
                    mv_acc=metrics['mv_acc'],
                    mv_auroc=metrics['mv_auroc']
                )
                pbar.update()

    avg_loss, avg_acc, avg_auroc, avg_mse, avg_rrt_acc, avg_rrt_auroc, avg_mv_acc, avg_mv_auroc = np.mean(val_losses), np.mean(val_acc), np.mean(val_auroc), np.mean(val_mse), np.mean(val_rrt_acc), np.mean(val_rrt_auroc), np.mean(val_mv_acc), np.mean(val_mv_auroc)
    return avg_loss, avg_acc, avg_auroc, avg_mse, avg_rrt_acc, avg_rrt_auroc, avg_mv_acc, avg_mv_auroc


def validate_one_epoch_auroc_pooled(model, dataloader, device):
    """Compute mortality AUROC by pooling predictions across all timesteps."""
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for X, y in dataloader:
            _, _, output_lens, predictions = model(X)

            for i, L in enumerate(output_lens):
                L = int(L)
                valid_preds = predictions[0][i, :L].squeeze(-1)
                valid_labels = y[i][:L, 0].float()

                pred_probs = torch.sigmoid(valid_preds)
                labels_binary = valid_labels.cpu().numpy().flatten()

                all_probs.append(pred_probs.cpu().detach().numpy().flatten())
                all_labels.append(labels_binary)

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    # AUROC requires both classes
    if len(np.unique(all_labels)) < 2:
        return np.nan

    return roc_auc_score(all_labels, all_probs)


def validate_one_epoch_CI(model, dataloader, device, n_bootstrap=1000):
    """Evaluate with bootstrap 95% confidence intervals over all outcomes."""
    model.eval()

    # collect per-sequence data for bootstrapping
    sequences = []

    with torch.no_grad():
        for X, y in dataloader:
            _, _, output_lens, preds = model(X)

            for i, L in enumerate(output_lens):
                L = int(L)
                seq = {}

                for j, (key, value) in enumerate(model.criteria.items()):
                    valid_preds = preds[j][i][:L].squeeze(-1)
                    valid_labels = y[i][:L, j].float()

                    if value['is_binary']:
                        probs = torch.sigmoid(valid_preds).cpu().numpy().flatten()
                        labels = valid_labels.cpu().numpy().flatten()
                        seq[key] = (labels, probs)
                    else:
                        preds_np = valid_preds.cpu().numpy().flatten()
                        labels_np = valid_labels.cpu().numpy().flatten()
                        seq[key] = (labels_np, preds_np)

                sequences.append(seq)

    def compute_metrics_from_sequences(seq_list):
        results = {}

        for key, value in model.criteria.items():
            labels = []
            preds = []

            for s in seq_list:
                l, p = s[key]
                labels.append(l)
                preds.append(p)

            labels = np.concatenate(labels)
            preds = np.concatenate(preds)

            if value['is_binary']:
                acc = np.mean((preds > 0.5) == labels)
                auc = roc_auc_score(labels, preds) if len(np.unique(labels)) > 1 else np.nan
                results[f'{key}_acc'] = acc
                results[f'{key}_auroc'] = auc
            else:
                mse_per_seq = [
                    mean_squared_error(s[key][0], s[key][1])
                    for s in seq_list
                ]
                results[f'{key}_mse'] = np.mean(mse_per_seq)

        return results

    point_estimates = compute_metrics_from_sequences(sequences)
    boot_results = {k: [] for k in point_estimates}

    n = len(sequences)
    print(f"Bootstrapping {n_bootstrap} times, from {n} sequences...")
    for _ in tqdm(range(n_bootstrap), desc="Bootstrapping"):
        idx = np.random.choice(n, n, replace=True)
        sample = [sequences[i] for i in idx]
        metrics = compute_metrics_from_sequences(sample)

        for k, v in metrics.items():
            boot_results[k].append(v)

    ci = {
        k: np.percentile(v, [2.5, 97.5])
        for k, v in boot_results.items()
    }

    return point_estimates, ci
