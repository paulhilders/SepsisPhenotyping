"""
Integrated Gradients attribution and cluster-level visualisation.

Computes feature-level attributions for SGROUP encoder representations using
Integrated Gradients, aggregates them per cluster, and produces circular
diverging bar charts and standard bar plots that summarise which features
drive each phenotype cluster.

Also provides helpers for printing colour-coded cluster summary tables and
for running single-sample cluster inference.

Example command:
    python integrated_gradients.py --model_checkpoint_path='model_checkpoints/aumcdb_main/SGROUPmodel_amsterdamumcdb__Epoch159_of_200.pth'
"""

import argparse
import torch
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import joblib
import matplotlib.pyplot as plt
import matplotlib.colors as colors

from experiment_config import *
from icu_dataset import *
from sgroup_model import *
from utils import *
from train_sgroup import *


# Define the argument parser
def parse_args():
    parser = argparse.ArgumentParser(description='Training script for sepsis patient phenotyping')

    # Numerical arguments
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for training')
    parser.add_argument('--embedding_size', type=int, default=32, help='Size of the embeddings')
    parser.add_argument('--test_set_fraction', type=float, default=0.15, help='Fraction of the dataset to use for testing')
    parser.add_argument('--val_set_fraction', type=float, default=0.15, help='Fraction of the dataset to use for validation')

    # Categorical/textual arguments
    parser.add_argument('--dataset', type=str, choices=['mimiciv', 'amsterdamumcdb'], default='amsterdamumcdb', help='Which dataset to use during training')
    parser.add_argument('--divergence_mode', type=str, choices=['mean_std', 'one_to_many'], default='one_to_many', help='Which divergence mode to use')
    parser.add_argument('--experiment_label', type=str, default='', help='Prefix label for model checkpoints')
    parser.add_argument('--data_path', type=str, default='../data_processing/data', help='Filename for saving the model')
    parser.add_argument('--save_folder', type=str, default='experiments/', help='Subfolder for saving model checkpoints (useful for bundling checkpoints for a single configuration). Note: do not forget to add \'/\' at the end.')
    parser.add_argument('--model_checkpoint_path', type=str, default='model_checkpoints/AUMCdb_full_run/SGROUPmodel_amsterdamumcdb__Epochs300_final.pth', help='Select model checkpoint to load for validation. Note that adding this argument means no model training occurs.')
    parser.add_argument('--IG_image_name', type=str, default='IG_visualisation', help='Save name for cluster visualisation')

    args = parser.parse_args()

    return args


# ANSI color codes
RED = '\033[91m'
BLUE = '\033[94m'
ORANGE = '\033[93m'
BLACK = '\033[30m'  # Default color for non-divergent values
RESET = '\033[0m'



def color_code_value(value, mean, std, divergence_mode, cluster_values):
    """Applies color code to a value based on the chosen divergence mode."""
    if divergence_mode == 'mean_std':
        if abs(value - mean) > 2 * std:
            return f"{RED}{value:10.2f}{RESET}"
        elif abs(value - mean) > std:
            return f"{ORANGE}{value:10.2f}{RESET}"
    
    elif divergence_mode == 'one_to_many':
        q1, q3 = np.percentile(cluster_values, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 2.0 * iqr  # Stricter margin
        upper_bound = q3 + 2.0 * iqr
        
        if value < lower_bound:
            return f"{RED}{value:>10.2f}{RESET}"  # Significantly lower
        elif value > upper_bound:
            return f"{BLUE}{value:>10.2f}{RESET}"  # Significantly higher
    
    # Default color for non-divergent values
    return f"{BLACK}{value:>10.2f}{RESET}"


def print_cluster_summary_table(test_data_clusters, n_clusters, features, outcomes, divergence_mode='mean_std', summary_metric='mean'):
    cluster_groups = test_data_clusters.groupby('cluster_id')
    header = ["Features", "Mean (±Cluster Std)"] + [f"Cluster {i}" for i in range(n_clusters)]
    table = [header]

    total_rows = len(test_data_clusters)
    cluster_sizes = cluster_groups.size()
    cluster_fractions = (cluster_sizes / total_rows * 100).round(2)
    cluster_size_row = ["N (%)", ""] + [f"{cluster_sizes[i]} ({cluster_fractions[i]}%)" for i in range(n_clusters)]
    table.append(cluster_size_row)

    for feature in features + outcomes:
        # Compute cluster-specific values based on the summary metric
        if summary_metric == 'mean':
            cluster_values = cluster_groups[feature].mean()
        elif summary_metric == 'median':
            cluster_values = cluster_groups[feature].median()
        else:
            raise ValueError("Invalid summary_metric. Choose 'mean' or 'median'.")

        # Compute inter-cluster mean and standard deviation (for the Mean ± Std column)
        inter_cluster_mean = cluster_values.mean()
        inter_cluster_std = cluster_values.std()

        # Populate row with summary metric for each cluster
        row = [feature, f"{inter_cluster_mean:6.2f} (±{inter_cluster_std:6.2f})"]
        for i in range(n_clusters):
            cluster_value = cluster_values.get(i, float('nan'))
            if divergence_mode == 'mean_std':
                cell = color_code_value(cluster_value, inter_cluster_mean, inter_cluster_std, 'mean_std', None)
            elif divergence_mode == 'one_to_many':
                cell = color_code_value(cluster_value, inter_cluster_mean, inter_cluster_std, 'one_to_many', cluster_values.drop(i).values)
            row.append(f"{cell:<20}")
        
        table.append(row)

    # Append cluster IDs as an additional row
    table.append(['Cluster_id', ''] + [f"{BLACK}{i:>10d}{RESET}" for i in range(n_clusters)])

    table_df = pd.DataFrame(table[1:], columns=table[0])
    print(table_df.to_string(index=False))


# Function to compute integrated gradients
def integrated_gradients(inputs, baseline, model, device, steps=50):
    # Scale inputs and compute gradients
    scaled_inputs = [baseline + (float(i) / steps) * (inputs - baseline) for i in range(steps + 1)]
    scaled_inputs = torch.stack(scaled_inputs).to(device)

    grads = []
    for inp in scaled_inputs:
        inp = inp.unsqueeze(0)
        inp.requires_grad = True
        model.zero_grad()

        # Forward pass through the encoder to get the encoded representation
        encoded, _ = model.encoder.lstm(inp)

        # Select the final hidden state as the target for gradients
        target_representation = encoded[:, -1, :]  # Shape: (hidden_dim,)

        # Compute gradients of the target representation with respect to inputs
        target_representation.sum().backward(retain_graph=True)

        grads.append(inp.grad.detach().clone())

    grads = torch.stack(grads)
    avg_grads = (grads[:-1] + grads[1:]) / 2.0
    integrated_grads = (inputs - baseline) * avg_grads.mean(dim=0)

    return integrated_grads


def compute_ig_results(args, model, val_data, val_dataloader, device):
    model.train()
    baseline = torch.tensor(val_data[FEATURES_INCLUDED].median().values, dtype=torch.float32).to(device)

    # Initialize a list to collect attributions
    all_attributions = []

    # Loop over the validation dataset
    for X, y in tqdm(val_dataloader):
        for batch_id in tqdm(range(len(X))):
            sequence = X[batch_id]

            # Ensure baseline and sub_seq have the same shape
            if sequence.shape[1] != baseline.shape[0]:
                baseline_subseq = baseline[:sequence.shape[1]].unsqueeze(0).repeat(sequence.shape[0], 1)
            else:
                baseline_subseq = baseline.unsqueeze(0).repeat(sequence.shape[0], 1)

            sequence = sequence.to(device)
            baseline_subseq = baseline_subseq.to(device)

            # Compute integrated gradients
            ig_attributions = integrated_gradients(sequence, baseline_subseq, model, device)

            for attr in ig_attributions[0].cpu().numpy():
                all_attributions.append(attr)

    all_attributions = np.stack(all_attributions)
    aggregated_attributions = np.mean(all_attributions, axis=0)

    print("Saving attribution maps...")
    joblib.dump(all_attributions, f"results/ig_results/{args.experiment_label}_test_all_attributions.joblib")
    joblib.dump(aggregated_attributions, f"results/ig_results/{args.experiment_label}_test_aggregated_attributions.joblib")
    return all_attributions, aggregated_attributions


class CircularDivergingBarChart:
    def __init__(self, data, title_text, feature_ranges, cluster_feature_means,
                 positive_color='#76c7c0', negative_color='#ff6f61',
                 inner_background_color='white', outer_background_color='lightgrey', figure_size=(12, 12),
                 alpha_bar=0.8, alpha_inner_background=0.2, alpha_outer_background=0.5,
                 title_fontsize=16, title_pad=30, label_fontsize=12, label_rotation=90, label_distance=1.2,
                 label_conversion_dict=None):
        
        self.data = data
        self.categories = list(data.keys())
        self.values = list(data.values())
        self.feature_ranges = feature_ranges  # Min and max values for each feature
        self.cluster_feature_means = cluster_feature_means  # Feature means for this cluster
        self.positive_color = positive_color
        self.negative_color = negative_color
        self.inner_background_color = inner_background_color
        self.outer_background_color = outer_background_color
        self.figure_size = figure_size
        self.alpha_bar = alpha_bar
        self.alpha_inner_background = alpha_inner_background
        self.alpha_outer_background = alpha_outer_background
        self.title_text = title_text
        self.title_fontsize = title_fontsize
        self.title_pad = title_pad
        self.label_fontsize = label_fontsize
        self.label_rotation = label_rotation
        self.label_distance = label_distance
        self.label_conversion_dict = label_conversion_dict or {}

    def _convert_label(self, label):
        """Convert the label using the label_conversion_dict."""
        return self.label_conversion_dict.get(label, label)

    def _determine_bar_sign(self, feature, feature_mean):
        """
        Determine the sign of the bar based on where the feature mean lies within its range.
        - If feature_mean is closer to the min, the bar is negative.
        - If feature_mean is closer to the max, the bar is positive.
        """
        min_val, max_val = self.feature_ranges[feature]
        midpoint = (min_val + max_val) / 2
        return 1 if feature_mean >= midpoint else -1

    def _compute_color(self, feature, feature_mean):
        # Normalize the feature_mean within its range
        min_val, max_val = self.feature_ranges[feature]
        normalized_val = (feature_mean - min_val) / (max_val - min_val)

        # Scale between negative_color, grey, and positive_color
        if normalized_val < 0.5:
            return colors.to_hex(
                colors.to_rgba(self.negative_color, alpha=1 - 2 * normalized_val)
            )
        else:
            return colors.to_hex(
                colors.to_rgba(self.positive_color, alpha=(2 * normalized_val - 1))
            )

    def plot(self, ax=None):
        N = len(self.categories)
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
        angles += angles[:1]  # Closing the circular plot

        # Prepare bar values and colors
        bar_values = []
        bar_colors = []
        for idx, feature in enumerate(self.categories):
            feature_mean = self.cluster_feature_means[feature]
            sign = self._determine_bar_sign(feature, feature_mean)
            bar_values.append(sign * abs(self.values[idx]))  # Adjust bar value based on sign
            bar_colors.append(self._compute_color(feature, feature_mean))

        # Add the closing element for bar_values and bar_colors
        bar_values += [bar_values[0]]
        bar_colors += [bar_colors[0]]

        if ax is None:
            fig, ax = plt.subplots(figsize=self.figure_size, subplot_kw=dict(polar=True))
        else:
            fig = None

        # Adjust angles for centering bars
        angles_shifted = [angle + (np.pi / N) for angle in angles[:-1]]

        # Plotting bars
        ax.bar(angles_shifted, bar_values[:-1], width=np.radians(360 / N),
            color=bar_colors[:-1], alpha=self.alpha_bar, edgecolor='k')

        # Inner and outer backgrounds
        r_inner = np.linspace(min(bar_values) * 1.1, 0, 100)
        theta = np.linspace(0, 2 * np.pi, 100)
        R_inner, Theta_inner = np.meshgrid(r_inner, theta)
        Z_inner = np.ones(R_inner.shape)
        ax.contourf(Theta_inner, R_inner, Z_inner, levels=1, colors=self.inner_background_color,
                    alpha=self.alpha_inner_background, zorder=-1)

        r_outer = np.linspace(0, max(bar_values) * 1.1, 100)
        R_outer, Theta_outer = np.meshgrid(r_outer, theta)
        Z_outer = np.ones(R_outer.shape)
        ax.contourf(Theta_outer, R_outer, Z_outer, levels=1, colors=self.outer_background_color,
                    alpha=self.alpha_outer_background, zorder=-1)

        # Labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([''] * N)
        ax.set_yticklabels([])  # Hide the radial ticks

        for angle, label in zip(angles_shifted, self.categories):
            converted_label = self._convert_label(label)
            angle_degrees = np.degrees(angle)

            # Adjust alignment and rotation based on the angle
            if 90 < angle_degrees <= 270:  # Bottom half of the plot
                horizontal_alignment = 'right'
                rotation = angle_degrees + 180  # Flip the text for readability
            else:  # Top half of the plot
                horizontal_alignment = 'left'
                rotation = angle_degrees
            ax.text(angle, max(bar_values) * self.label_distance, converted_label, size=self.label_fontsize,
                rotation=rotation, rotation_mode='anchor',  # Rotate around the anchor point
                horizontalalignment=horizontal_alignment, verticalalignment='center')

        # Title
        ax.set_title(self.title_text, fontsize=self.title_fontsize, pad=self.title_pad,
                    y=1.2)  # Adjust the title position

        return fig


def visualize_bars(aggregated_attributions, cluster_attr, n_clusters, save_path, mean_diff=False):
    fig, axs = plt.subplots(n_clusters, 1, figsize=(16, 30), sharey=True)

    for i, (attr, attr_mean, attr_std) in enumerate(cluster_attr):
        if mean_diff:
            attr_mean_diff = attr_mean - aggregated_attributions
            axs[i].bar(range(len(FEATURES_INCLUDED)), attr_mean_diff)
            axs[i].set_xticks(range(len(FEATURES_INCLUDED)), FEATURES_INCLUDED, rotation=45)
            axs[i].set_xlabel('Features')
            axs[i].set_ylabel('Average Attribution')
            axs[i].set_title(f'Average Feature Attribution divergence (Cluster {i})')
        else:
            axs[i].bar(range(len(FEATURES_INCLUDED)), attr_mean)
            axs[i].set_xticks(range(len(FEATURES_INCLUDED)), FEATURES_INCLUDED, rotation=45)
            axs[i].set_xlabel('Features')
            axs[i].set_ylabel('Average Attribution')
            axs[i].set_title(f'Average Feature Attributions (Cluster {i})')

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')


def visualize_ig_results(args, val_data_clusters, all_attributions, aggregated_attributions, n_clusters, results_folder='ig_results', prefix=''):
    temp = val_data_clusters.copy().reset_index()
    cluster_ids = []
    for cluster_nr in tqdm(range(n_clusters)):
        cluster_ids.append(temp[temp.cluster_id == cluster_nr].index.tolist())

    cluster_attr = []
    cluster_feature_means = []  # Store feature means for coloring
    for ids in tqdm(cluster_ids):
        # Attribution values
        attr = all_attributions[ids]
        attr_mean = np.mean(attr, axis=0)
        attr_std = np.std(attr, axis=0)
        cluster_attr.append((attr, attr_mean, attr_std))

        # Feature values
        cluster_data = temp.iloc[ids]
        feat_mean = cluster_data[FEATURES_INCLUDED].mean().values
        cluster_feature_means.append(feat_mean)

    # Calculate feature ranges (min and max feature means across clusters)
    feature_ranges = {}
    for feature_idx, feature in enumerate(FEATURES_INCLUDED):
        feature_values = [feat_mean[feature_idx] for feat_mean in cluster_feature_means]
        feature_ranges[feature] = (min(feature_values), max(feature_values))

    visualize_bars(aggregated_attributions, cluster_attr, n_clusters, save_path=f"results/{results_folder}/{prefix}{args.dataset}_{args.experiment_label}_barplot_mean.png")
    visualize_bars(aggregated_attributions, cluster_attr, n_clusters, save_path=f"results/{results_folder}/{prefix}{args.dataset}_{args.experiment_label}_barplot_mean_diff.png", mean_diff=True)

    # Calculate the number of rows for a two-column layout
    n_rows = (n_clusters + 1) // 2  # Add 1 to account for odd numbers

    fig, axs = plt.subplots(n_rows, 2, figsize=(16, 8 * n_rows), subplot_kw=dict(polar=True))

    # Flatten the axes array for easy indexing
    axs = axs.flatten()

    for i, (attr, attr_mean, attr_std) in enumerate(cluster_attr):
        title = f'Cluster {i}'
        attr_mean_diff = attr_mean - aggregated_attributions
        plot_values = dict(zip(FEATURES_INCLUDED, attr_mean_diff))
        cluster_means = dict(zip(FEATURES_INCLUDED, cluster_feature_means[i]))  # Feature means for coloring
        chart = CircularDivergingBarChart(
            data=plot_values, title_text=title,
            feature_ranges=feature_ranges, cluster_feature_means=cluster_means,
            label_conversion_dict=LABEL_CONVERSION_DICT
        )
        chart.plot(ax=axs[i])  # Plot directly onto the existing axis

    # Hide unused subplots if the total number of plots is odd
    for j in range(i + 1, len(axs)):
        axs[j].axis('off')

    fig.tight_layout(h_pad=0.7, w_pad=1.0)
    save_path = f"results/{results_folder}/{prefix}{args.dataset}_{args.experiment_label}_circular_barplot_mean_diff.png"
    fig.savefig(save_path, bbox_inches='tight')


def cluster_inference(args, model, clusterer, x, n_clusters, device):
    x = torch.tensor(x).to(torch.float32).to('cpu').unsqueeze(0)
    model = model.to('cpu')
    with torch.no_grad():
        encoded, _ = model.encoder.lstm(x)
        encoded = encoded.cpu().numpy().squeeze()
        if len(encoded.shape) == 1:
            encoded = encoded.reshape(1, -1)

        pred = clusterer.predict(encoded)
        return np.eye(n_clusters)[pred]


def run_integrated_gradients(args, train_dataloader=None, test_dataloader=None):
    # Set seeds for reproducibility
    set_seeds(args.seed)

    # Initialise datasets
    data_path = '../data_processing/data'
    df = load_data(data_path, args.dataset)
    train_data, val_data, test_data = split_data(args, df)
    train_dataset, val_dataset, test_dataset, train_dataloader, val_dataloader, test_dataloader = initialise_dataset(args, train_data, val_data, test_data)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device} ({torch.cuda.get_device_name(device)})')

    print('*** LOADING test_data_clusters ***')
    test_data_clusters = pd.read_csv(f'results/encodings/{args.experiment_label}_test_data_clusters.csv')
    n_clusters = test_data_clusters.cluster_id.max() + 1
    print_cluster_summary_table(test_data_clusters, n_clusters, FEATURES_INCLUDED, OUTCOMES_INCLUDED, divergence_mode='one_to_many')
    print(f'\t -> Derived number of clusters = {n_clusters}')

    print('*** LOADING MODEL ***')
    # Initialise model and optimizer
    model = SGROUP_Network(input_dim=len(FEATURES_INCLUDED), hidden_dim=args.embedding_size, device=device)
    try:
        model.load_state_dict(torch.load(args.model_checkpoint_path, map_location=device))
    except:
        raise Exception("Model could not be loaded. Please enter a valid model checkpoint.")
    
    # Compute attribution maps using Integrated Gradients
    all_attributions, aggregated_attributions = compute_ig_results(args, model, test_data, test_dataloader, device)
    visualize_ig_results(args, test_data_clusters, all_attributions, aggregated_attributions, n_clusters)

if __name__ == '__main__':
    args = parse_args()
    run_integrated_gradients(args)
