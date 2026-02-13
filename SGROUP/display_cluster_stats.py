"""
Cluster-level descriptive statistics and visualisation.

Loads clustered validation data and prints a colour-coded summary table
of feature and outcome statistics per cluster. Optionally saves the table
to CSV and generates feature distribution plots for inspection.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import ceil
import argparse
from datetime import datetime
from experiment_config import FEATURES_INCLUDED, OUTCOMES_INCLUDED, LABEL_CONVERSION_DICT

# Configuration for non-normal variables and decimal places
NON_NORMAL_VARS = [
    'bun', 'creatinine', 'glucose', 'inr', 'spo2', 
    'pao2', 'paco2', 'ph', 'platelet', 'wbc', 'LOS_remaining_days',
]

# Configuration for binary variables that should be displayed as N (%)
BINARY_VARS = [
    '90day_mortality',
    'gender',
    'rrt_next_timestep',
    'mv_next_timestep',
    'weight_null',
    'height_null'
]

SPECIAL_DECIMALS = [
    ('ph', 2),           # pH typically shown with 2 decimals
    ('admission_age_norm', 2),  # Age typically shown as whole numbers
    ('weight_norm', 2),  # Weight typically shown as whole numbers
    ('height_norm', 2),  # Height typically shown as whole numbers
    ('calcium', 2),
    ('hematocrit', 3)
]
SPECIAL_DECIMALS_DICT = dict(SPECIAL_DECIMALS)

# ANSI color codes for terminal output
RED = '\033[91m'
BLUE = '\033[94m'
ORANGE = '\033[93m'
BLACK = '\033[30m'  # Default color for non-divergent values
RESET = '\033[0m'

def get_decimals(feature):
    """Get the number of decimal places for a feature."""
    return SPECIAL_DECIMALS_DICT.get(feature, 1)

def format_value(value, feature):
    """Format a value with the appropriate number of decimal places."""
    decimals = get_decimals(feature)
    return f"{value:.{decimals}f}"

def format_binary_stats(group_data):
    """Format statistics for binary variables as N (%)."""
    n_positive = group_data.sum()
    total = len(group_data)
    percentage = (n_positive / total * 100)
    return n_positive, f"{int(n_positive)} ({percentage:.1f}%)"

def color_code_value(value, mean, std, divergence_mode, cluster_values, feature, variability_text=""):
    """Applies color code to a value based on the chosen divergence mode."""
    if feature in BINARY_VARS:
        # For binary variables, format as percentage
        percentage = value * 100
        formatted_value = f"{percentage:.1f}%"
    else:
        formatted_value = format_value(value, feature)
        if variability_text:
            formatted_value = f"{formatted_value} {variability_text}"
    
    if divergence_mode == 'one_to_many':
        q1, q3 = np.percentile(cluster_values, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 2.0 * iqr  # Stricter margin
        upper_bound = q3 + 2.0 * iqr
        
        if value < lower_bound:
            return f"{RED}{formatted_value:>20}{RESET}"  # Significantly lower
        elif value > upper_bound:
            return f"{BLUE}{formatted_value:>20}{RESET}"  # Significantly higher
    
    # Default color for non-divergent values
    return f"{BLACK}{formatted_value:>20}{RESET}"

def get_feature_stats(group_data, feature):
    """Get appropriate statistics for a feature."""
    if feature in BINARY_VARS:
        stat, text = format_binary_stats(group_data)
        return stat, text
    elif feature in NON_NORMAL_VARS:
        median = group_data.median()
        q1 = group_data.quantile(0.25)
        q3 = group_data.quantile(0.75)
        return median, f"{format_value(median, feature)} [{format_value(q1, feature)}, {format_value(q3, feature)}]"
    else:
        mean = group_data.mean()
        std = group_data.std()
        return mean, f"{format_value(mean, feature)} (±{format_value(std, feature)})"

def format_value_for_csv(value, feature, variability_text=""):
    """Format a value for CSV output without color codes."""
    if feature in BINARY_VARS:
        # For binary variables, format as percentage
        if isinstance(value, str) and '(' in value:  # Already formatted as "N (%)"
            return value
        percentage = value * 100
        return f"{percentage:.1f}%"
    else:
        formatted_value = format_value(value, feature)
        if variability_text:
            formatted_value = f"{formatted_value} {variability_text}"
        return formatted_value

def create_table_data(test_data_clusters, n_clusters, features, outcomes, divergence_mode='one_to_many', for_csv=False):
    """Create table data with or without color formatting."""
    cluster_groups = test_data_clusters.groupby('cluster_id')
    header = ["Features", "Overall"] + [f"Cluster {i}" for i in range(n_clusters)]
    table = [header]

    # Add row counts
    total_rows = len(test_data_clusters)
    cluster_sizes = cluster_groups.size()
    cluster_fractions = (cluster_sizes / total_rows * 100).round(1)
    cluster_size_row = ["N (%)", f"{total_rows} (100.0%)"] + [f"{cluster_sizes[i]} ({cluster_fractions[i]}%)" for i in range(n_clusters)]
    table.append(cluster_size_row)

    for feature in features + outcomes:
        # Get display name for feature
        display_name = LABEL_CONVERSION_DICT.get(feature, feature)
        
        # Get cluster-specific values first
        if feature in BINARY_VARS:
            cluster_values = cluster_groups[feature].mean()
            overall_mean = cluster_values.mean()
            overall_text = f"{int(total_rows * overall_mean)} ({overall_mean * 100:.1f}%)"
        elif feature in NON_NORMAL_VARS:
            cluster_values = cluster_groups[feature].median()
            overall_median = cluster_values.median()
            overall_q1 = cluster_values.quantile(0.25)
            overall_q3 = cluster_values.quantile(0.75)
            overall_text = f"{format_value(overall_median, feature)} [{format_value(overall_q1, feature)}, {format_value(overall_q3, feature)}]"
        else:
            cluster_values = cluster_groups[feature].mean()
            overall_mean = cluster_values.mean()
            overall_std = cluster_values.std()
            overall_text = f"{format_value(overall_mean, feature)} (±{format_value(overall_std, feature)})"

        inter_cluster_mean = cluster_values.mean()
        inter_cluster_std = cluster_values.std()

        # Populate row
        row = [display_name, overall_text]
        for i in range(n_clusters):
            cluster_value = cluster_values.get(i, float('nan'))
            if feature in BINARY_VARS:
                cluster_data = test_data_clusters[test_data_clusters['cluster_id'] == i][feature]
                _, cell_text = format_binary_stats(cluster_data)
                row.append(cell_text if for_csv else f"{cell_text:<20}")
            else:
                cluster_data = test_data_clusters[test_data_clusters['cluster_id'] == i][feature]
                if feature in NON_NORMAL_VARS:
                    q1 = cluster_data.quantile(0.25)
                    q3 = cluster_data.quantile(0.75)
                    variability_text = f"[{format_value(q1, feature)}, {format_value(q3, feature)}]"
                else:
                    sd = cluster_data.std()
                    variability_text = f"(±{format_value(sd, feature)})"
                
                if for_csv:
                    cell = format_value_for_csv(cluster_value, feature, variability_text)
                else:
                    other_clusters = cluster_values.drop(i)
                    cell = color_code_value(cluster_value, inter_cluster_mean, inter_cluster_std, 
                                          divergence_mode, other_clusters, feature, variability_text)
                row.append(cell)
        
        table.append(row)

    # Append cluster IDs as an additional row
    if for_csv:
        table.append(['Cluster_id', ''] + [str(i) for i in range(n_clusters)])
    else:
        table.append(['Cluster_id', ''] + [f"{BLACK}{i:>10d}{RESET}" for i in range(n_clusters)])

    return table

def save_table_to_csv(table_data, dataset_name, n_clusters, output_dir='results/cluster_stats'):
    """Save the cluster statistics table to a CSV file."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{dataset_name}_cluster_stats_{n_clusters}clusters_{timestamp}.csv"
    filepath = os.path.join(output_dir, filename)
    
    df = pd.DataFrame(table_data[1:], columns=table_data[0])
    df.to_csv(filepath, index=False)
    print(f"\nCluster statistics saved to: {filepath}")

def print_cluster_summary_table(test_data_clusters, n_clusters, features, outcomes, divergence_mode='one_to_many', save_csv=True, dataset_name=None):
    """Print the cluster summary table and optionally save to CSV."""
    # Create display table with colors
    display_table = create_table_data(test_data_clusters, n_clusters, features, outcomes, divergence_mode, for_csv=False)
    table_df = pd.DataFrame(display_table[1:], columns=display_table[0])
    print(table_df.to_string(index=False))
    
    # Save to CSV if requested
    if save_csv and dataset_name:
        csv_table = create_table_data(test_data_clusters, n_clusters, features, outcomes, divergence_mode, for_csv=True)
        save_table_to_csv(csv_table, dataset_name, n_clusters)

def plot_feature_distributions(data, dataset_name):
    """
    Create a grid of histograms for all features to visualize their distributions.
    
    Args:
        data (pd.DataFrame): DataFrame containing the features
        dataset_name (str): Name of the dataset for the plot title and filename
    """
    # Get all features excluding binary variables and cluster_id
    features_to_plot = [f for f in FEATURES_INCLUDED + OUTCOMES_INCLUDED 
                       if f not in BINARY_VARS and f != 'cluster_id']
    
    # Calculate grid dimensions
    n_features = len(features_to_plot)
    n_cols = 3
    n_rows = ceil(n_features / n_cols)
    
    # Create figure
    fig = plt.figure(figsize=(15, 4 * n_rows))
    fig.suptitle(f'Feature Distributions - {dataset_name}', fontsize=16, y=0.95)
    
    # Create histograms
    for idx, feature in enumerate(features_to_plot, 1):
        ax = plt.subplot(n_rows, n_cols, idx)
        
        # Get display name
        display_name = LABEL_CONVERSION_DICT.get(feature, feature)
        
        # Create histogram
        data[feature].hist(bins=50, ax=ax, density=True)
        
        # Add a kernel density estimate
        data[feature].plot(kind='kde', ax=ax, color='red', linewidth=2)
        
        # Add labels
        ax.set_title(display_name)
        ax.set_xlabel('Value')
        ax.set_ylabel('Density')
        
        # Add statistics
        mean = data[feature].mean()
        median = data[feature].median()
        skew = data[feature].skew()
        ax.text(0.02, 0.98, f'Mean: {mean:.2f}\nMedian: {median:.2f}\nSkew: {skew:.2f}',
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the plot
    save_path = f'results/clustering_results/{dataset_name}_feature_distributions.png'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"Feature distribution plot saved to {save_path}")

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Display and analyze cluster statistics')
    parser.add_argument('--dataset', type=str, choices=['MIMIC', 'AUMC'], required=True,
                      help='Dataset to analyze (MIMIC or AUMC)')
    parser.add_argument('--no-save-csv', action='store_true',
                      help='Do not save results to CSV file')
    parser.add_argument('--plot-distributions', action='store_true',
                      help='Generate feature distribution plots')
    return parser.parse_args()

def main():
    # Parse command line arguments
    args = parse_args()
    
    # Set up file paths based on dataset
    folder = "results/experiment_results/6clusters_AUMCmodel"
    if args.dataset == 'MIMIC':
        data_file = f"{folder}/_main_validation_data_clustersMIMIC.csv"
    else:  # AUMC
        data_file = f"{folder}/_main_validation_data_clusters.csv"

    if not os.path.exists(data_file):
        print(f"Error: Could not find data file at {data_file}")
        print("Please make sure you're running this script from the correct directory")
        return

    print(f"Loading data from {data_file}...")
    val_data_clusters = pd.read_csv(data_file)

    # Remove any unnamed columns
    col_remove = [col for col in val_data_clusters.columns if 'Unnamed' in col]
    val_data_clusters.drop(columns=col_remove, inplace=True)

    # Get number of clusters
    n_clusters = val_data_clusters.cluster_id.max() + 1
    print(f"\nFound {n_clusters} clusters in the data")

    # Create distribution plots if requested
    if args.plot_distributions:
        print("\nGenerating feature distribution plots...")
        plot_feature_distributions(val_data_clusters, args.dataset)

    # Print the cluster summary table
    print('\nCLUSTER SUMMARY')
    print('=' * 80)
    print("Red = significantly lower than other clusters")
    print("Blue = significantly higher than other clusters")
    print('=' * 80)
    print_cluster_summary_table(
        val_data_clusters, 
        n_clusters, 
        FEATURES_INCLUDED, 
        OUTCOMES_INCLUDED,
        save_csv=not args.no_save_csv,
        dataset_name=args.dataset
    )

if __name__ == '__main__':
    main() 