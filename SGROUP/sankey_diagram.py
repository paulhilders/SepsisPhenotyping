"""
Cluster trajectory visualisation (stacked area + Sankey diagrams).

Provides utilities to visualise how patients transition between phenotype
clusters over time, either as:

A stacked area plot showing cluster proportions over time, or

A Sankey diagram illustrating transitions between clusters across
predefined time intervals (optionally including terminal states such as
death vs survival).
"""

import os
import random
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

import plotly.graph_objects as go

from utils import *


def visualize_cluster_progression(df, time_column='window_id', patient_column='visit_occurrence_id',
                                  cluster_column='cluster_id', time_mode='absolute', max_timesteps=200):
    """
    Visualize patient progression through clusters over time.

    Args:
        df (pd.DataFrame): DataFrame with columns for patient IDs, time, and cluster labels.
        time_column (str): Column representing time steps (default: 'window_id').
        patient_column (str): Column representing patient IDs (default: 'visit_occurrence_id').
        cluster_column (str): Column representing cluster labels (default: 'cluster_id').
        time_mode (str): Either 'absolute' for actual time steps or 'normalized' to align trajectories.
        max_timesteps (int): Maximum number of time steps to visualize for absolute mode.

    Returns:
        None (shows a plot).
    """
    if time_mode == 'normalized':
        # Normalize time for each patient (rescale to 0-100% of trajectory)
        df['normalized_time'] = df.groupby(patient_column)[time_column].transform(
            lambda x: x / x.max()
        )
        time_column = 'normalized_time'
        xlabel = 'Trajectory Progression (%)'
    else:  # Absolute time mode
        # Keep absolute time, truncate long trajectories
        xlabel = 'Time (hours)'
        df = df[df[time_column] <= max_timesteps]

    # Group by time intervals and clusters
    cluster_counts = df.groupby([time_column, cluster_column]).size().unstack(fill_value=0)

    # Normalize counts to proportions
    cluster_proportions = cluster_counts.div(cluster_counts.sum(axis=1), axis=0)

    # Plot as a stacked line chart
    fig, ax = plt.subplots(figsize=(12, 6))
    cluster_proportions.plot.area(ax=ax, colormap='viridis', alpha=0.8)

    # Add titles and labels
    ax.set_title('Cluster Progression Over Time', fontsize=16)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel('Proportion of Patients', fontsize=12)

    if time_mode == 'absolute':
        xticks = range(0, max_timesteps + 1, 6)  # 6 steps = 24 hours
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{x * 4}" for x in xticks])  # Convert to hours

    plt.tight_layout()
    plt.show()


def visualize_cluster_sankey(df, time_column='window_id', patient_column='visit_occurrence_id', 
                                                    cluster_column='cluster_id', time_interval=24, timestep_hours=4, 
                                                    max_time=96, normalize=False):
    """
    Visualize patient progression through clusters using a Sankey diagram with consistent node colors across layers.

    Args:
        df (pd.DataFrame): DataFrame with columns for patient IDs, time, and cluster labels.
        time_column (str): Column representing time steps (default: 'window_id').
        patient_column (str): Column representing patient IDs (default: 'visit_occurrence_id').
        cluster_column (str): Column representing cluster labels (default: 'cluster_id').
        time_interval (int): Duration (in hours) for each Sankey layer (default: 24).
        timestep_hours (int): Duration (in hours) of each original timestep in `time_column` (default: 4).
        max_time (int): Maximum duration (in hours) to include in the diagram (default: 96).
        normalize (bool): Whether to normalize flows across transitions.

    Returns:
        None (renders a Sankey diagram).
    """
    # Group time_column into larger intervals
    df['grouped_time'] = (df[time_column] * timestep_hours // time_interval).astype(int)

    # Limit to the maximum duration
    df = df[df['grouped_time'] <= max_time // time_interval]

    # Initialize layers and ensure each has exactly N nodes
    clusters = sorted(df[cluster_column].unique())
    layers = df['grouped_time'].unique()

    # Generate transitions
    transitions = []
    for patient_id, group in df.groupby(patient_column):
        group = group.sort_values(by=time_column)
        for t in range(group['grouped_time'].min(), group['grouped_time'].max()):
            src = group.loc[group['grouped_time'] == t, cluster_column]
            tgt = group.loc[group['grouped_time'] == t + 1, cluster_column]
            if not src.empty and not tgt.empty:
                src_value = np.argmax(np.bincount(src.values))
                tgt_value = np.argmax(np.bincount(tgt.values))
                transitions.append((t, src_value, t + 1, tgt_value))

    # Create a DataFrame for transitions
    transition_df = pd.DataFrame(transitions, columns=['time_from', 'cluster_from', 'time_to', 'cluster_to'])

    # Count transitions between nodes
    transition_counts = transition_df.groupby(
        ['time_from', 'cluster_from', 'time_to', 'cluster_to']
    ).size().reset_index(name='count')

    # Normalize counts if required
    if normalize:
        transition_counts['count'] /= transition_counts['count'].sum()

    # Generate node labels and indices
    nodes = []
    for layer in layers:
        for cluster in clusters:
            nodes.append(f"Time {layer * time_interval}h, Cluster {cluster}")

    node_indices = {node: idx for idx, node in enumerate(nodes)}

    # Map transitions to node indices
    transition_counts['source'] = transition_counts.apply(
        lambda x: node_indices[f"Time {x['time_from'] * time_interval}h, Cluster {x['cluster_from']}"], axis=1
    )
    transition_counts['target'] = transition_counts.apply(
        lambda x: node_indices[f"Time {x['time_to'] * time_interval}h, Cluster {x['cluster_to']}"], axis=1
    )

    # Assign consistent colors to clusters
    cluster_colors = {cluster: f"hsl({360 * cluster / len(clusters)}, 70%, 50%)" for cluster in clusters}
    node_colors = [cluster_colors[int(node.split('Cluster ')[-1])] for node in nodes]

    # Sankey inputs
    sources = transition_counts['source'].tolist()
    targets = transition_counts['target'].tolist()
    values = transition_counts['count'].tolist()

    # Plot Sankey diagram
    fig = go.Figure(go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=nodes,
            color=node_colors  # Use consistent cluster colors
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values
        )
    ))

    fig.update_layout(
        title_text="Simplified Sankey Diagram of Cluster Progression with Consistent Colors",
        font_size=10
    )

    fig.show()


def visualize_cluster_sankey_with_terminals(df, time_column='window_id', patient_column='visit_occurrence_id', 
                                                    cluster_column='cluster_id', time_interval=24, timestep_hours=4, 
                                                    max_time=96, normalize=False):
    """
    Visualize patient progression through clusters using a Sankey diagram with consistent node colors across layers.

    Args:
        df (pd.DataFrame): DataFrame with columns for patient IDs, time, and cluster labels.
        time_column (str): Column representing time steps (default: 'window_id').
        patient_column (str): Column representing patient IDs (default: 'visit_occurrence_id').
        cluster_column (str): Column representing cluster labels (default: 'cluster_id').
        time_interval (int): Duration (in hours) for each Sankey layer (default: 24).
        timestep_hours (int): Duration (in hours) of each original timestep in `time_column` (default: 4).
        max_time (int): Maximum duration (in hours) to include in the diagram (default: 96).
        normalize (bool): Whether to normalize flows across transitions.

    Returns:
        None (renders a Sankey diagram).
    """
    # Group time_column into larger intervals
    df['grouped_time'] = (df[time_column] * timestep_hours // time_interval).astype(int)

    # Limit to the maximum duration
    df = df[df['grouped_time'] <= max_time // time_interval]

    # Initialize layers and ensure each has exactly N nodes
    clusters = sorted(df[cluster_column].unique())
    n_clusters = len(clusters)
    clusters.append(n_clusters)
    clusters.append(n_clusters + 1)

    layers = df['grouped_time'].unique()

    # Generate transitions
    transitions = []
    i = 0
    for patient_id, group in df.groupby(patient_column):
        
        group = group.sort_values(by=time_column)
        for t in range(group['grouped_time'].min(), group['grouped_time'].max()):
            src = group.loc[group['grouped_time'] == t, cluster_column]
            tgt = group.loc[group['grouped_time'] == t + 1, cluster_column]
            if not src.empty and not tgt.empty:
                
                src_value = np.argmax(np.bincount(src.values))
                tgt_value = np.argmax(np.bincount(tgt.values))
                # print(tgt_value)
                
                transitions.append((t, src_value, t + 1, tgt_value))

        if group['grouped_time'].max() < max_time // time_interval:
            last_time = group['grouped_time'].max()
            # last_cluster = group.loc[group['grouped_time'] == last_time, cluster_column].values[0]
            src = group.loc[group['grouped_time'] == last_time, cluster_column]
            last_cluster = np.argmax(np.bincount(src.values))
            mortality_status = group['90day_mortality'].iloc[-1]

            placeholder = n_clusters if mortality_status == 1 else n_clusters + 1
            transitions.append((last_time, last_cluster, last_time + 1, placeholder))

    # Create a DataFrame for transitions
    transition_df = pd.DataFrame(transitions, columns=['time_from', 'cluster_from', 'time_to', 'cluster_to'])

    # Count transitions between nodes
    transition_counts = transition_df.groupby(
        ['time_from', 'cluster_from', 'time_to', 'cluster_to']
    ).size().reset_index(name='count')

    # Normalize counts if required
    if normalize:
        transition_counts['count'] /= transition_counts['count'].sum()

    # Generate node labels and indices
    nodes = []
    for layer in layers:
        for cluster in clusters:
            nodes.append(f"Time {layer * time_interval}h, Cluster {cluster}")
        nodes.append(f"Time {layer * time_interval}h, Cluster 6")
        nodes.append(f"Time {layer * time_interval}h, Cluster 7")

    node_indices = {node: idx for idx, node in enumerate(nodes)}

    # Map transitions to node indices
    transition_counts['source'] = transition_counts.apply(
        lambda x: node_indices[f"Time {x['time_from'] * time_interval}h, Cluster {x['cluster_from']}"], axis=1
    )
    transition_counts['target'] = transition_counts.apply(
        lambda x: node_indices[f"Time {x['time_to'] * time_interval}h, Cluster {x['cluster_to']}"], axis=1
    )

    # Assign consistent colors to clusters
    cluster_colors = {cluster: f"hsl({360 * cluster / len(clusters)}, 70%, 50%)" for cluster in clusters}
    node_colors = [cluster_colors[int(node.split('Cluster ')[-1])] for node in nodes]

    # Sankey inputs
    sources = transition_counts['source'].tolist()
    targets = transition_counts['target'].tolist()
    values = transition_counts['count'].tolist()

    nodes = [
        label.replace("Cluster 6", "Died").replace("Cluster 7", "Survived") 
        if "Cluster 6" in label or "Cluster 7" in label else label
        for label in nodes
    ]

    # Plot Sankey diagram
    fig = go.Figure(go.Sankey(
        arrangement='freeform',
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=nodes,
            color=node_colors  # Use consistent cluster colors
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values
        )
    ))

    # Add vertical lines for timestamps
    n_intervals = max_time // time_interval
    time_labels = [f"Time {i * time_interval}h" for i in range(n_intervals+1)]
    for i, label in enumerate(time_labels):
        fig.add_shape(
            type="line",
            x0=i/n_intervals, x1=i/n_intervals,
            y0=0, y1=1,
            xref="paper", yref="paper",
            line=dict(color="gray", dash="dot")
        )
        fig.add_annotation(
            x=i/n_intervals, y=1.05, text=label, showarrow=False, xref="paper", yref="paper"
        )

    fig.add_shape(
        type="line",
        x0=1 + 1/n_intervals, x1=1 + 1/n_intervals,
        y0=0, y1=1,
        xref="paper", yref="paper",
        line=dict(color="gray", dash="dot")
    )

    fig.show()


def generate_sankey_diagram():
    folder = "results/experiment_results/6clusters_AUMCmodel_fullMIMIC"
    mimic_df = pd.read_csv(f"{folder}/_main_validation_data_clustersMIMIC.csv")

    # visualize_cluster_progression(aumc_df, time_column='window_id', patient_column='visit_occurrence_id',
    #                               cluster_column='cluster_id', time_mode='absolute')
    
    # visualize_cluster_sankey_with_terminals(aumc_df, time_column='window_id', patient_column='visit_occurrence_id', 
    #                          cluster_column='cluster_id', time_interval=12, timestep_hours=4,
    #                          max_time=168, normalize=False)

    visualize_cluster_sankey_with_terminals(mimic_df, time_column='window_id', patient_column='stay_id', 
                             cluster_column='cluster_id', time_interval=12, timestep_hours=4,
                             max_time=168, normalize=False)


if __name__ == '__main__':
    generate_sankey_diagram()