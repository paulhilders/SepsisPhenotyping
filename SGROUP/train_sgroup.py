"""
Training script for the SGROUP sepsis phenotyping model.

Handles argument parsing, model training with checkpointing, encoding
generation, clustering (with silhouette-based cluster selection), and
optional t-SNE cluster projection.
"""

import argparse
import os
import random
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_samples, silhouette_score

from experiment_config import *
from icu_dataset import *
from sgroup_model import *
from utils import *



# Define the argument parser
def parse_args():
    parser = argparse.ArgumentParser(description='Training script for sepsis patient phenotyping')

    # Numerical arguments
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for training')
    parser.add_argument('--embedding_size', type=int, default=32, help='Size of the embeddings')
    parser.add_argument('--n_epochs', type=int, default=10, help='Number of epochs for training')
    parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning rate for the optimizer')
    parser.add_argument('--test_set_fraction', type=float, default=0.15, help='Fraction of the dataset to use for testing')
    parser.add_argument('--val_set_fraction', type=float, default=0.15, help='Fraction of the dataset to use for validation')
    parser.add_argument('--save_interval', type=int, default=1, help='Number of epochs between each checkpoint save')
    parser.add_argument('--n_clusters', type=int, default=0, help='Desired number of clusters')

    # Categorical/textual arguments
    parser.add_argument('--dataset', type=str, choices=['mimiciv', 'amsterdamumcdb'], default='amsterdamumcdb', help='Which dataset to use during training')
    parser.add_argument('--experiment_label', type=str, default='', help='Prefix label for model checkpoints')
    parser.add_argument('--data_path', type=str, default='../data_processing/data', help='Filename for saving the model')
    parser.add_argument('--save_folder', type=str, default='experiments/', help='Subfolder for saving model checkpoints (useful for bundling checkpoints for a single configuration). Note: do not forget to add \'/\' at the end.')
    parser.add_argument('--model_checkpoint_path', type=str, default='', help='Select model checkpoint to load for validation. Note that adding this argument means no model training occurs.')
    parser.add_argument('--cluster_image_name', type=str, default='cluster_visualisation', help='Save name for cluster visualisation')
    
    # Boolean arguments
    parser.add_argument('--save_results', action='store_true', default=True, help='Whether to save the model and results (default: True)')
    parser.add_argument('--continue_training', action='store_true', default=False, help='Whether to continue training in existing experiment folder, using last checkpoint (default: False)')
    

    args = parser.parse_args()

    if args.save_folder[-1] != '/':
        args.save_folder = args.save_folder + "/"

    if args.save_results:
        print(f'Checking if folder {args.save_folder} exists...')
        Path(f'model_checkpoints/{args.save_folder}').mkdir(parents=True, exist_ok=True)

    return args


def train_model(args, model, train_dataloader, test_dataloader, optimizer, device, continue_from_epoch=0):
    for epoch in range(args.n_epochs):
        train_loss, train_acc, train_auroc, train_mse, train_rrt_acc, train_rrt_auroc, train_mv_acc, train_mv_auroc = train_one_epoch(model, train_dataloader, optimizer, device)
        val_loss, val_acc, val_auroc, val_mse, val_rrt_acc, val_rrt_auroc, val_mv_acc, val_mv_auroc = validate_one_epoch(model, test_dataloader, device)
        print(f'Epoch [{continue_from_epoch + epoch + 1}/{continue_from_epoch + args.n_epochs}], Loss: {train_loss:.4f} | {val_loss:.4f}, Mortality Accuracy: {train_acc:.4f} | {val_acc:.4f}, Mortality AUROC: {train_auroc:.4f} | {val_auroc:.4f}, LOS MSE: {train_mse:.4f} | {val_mse:.4f}, RRT Accuracy: {train_rrt_acc:.4f} | {val_rrt_acc:.4f}, RRT AUROC: {train_rrt_auroc:.4f} | {val_rrt_auroc:.4f}, MV Accuracy: {train_mv_acc:.4f} | {val_mv_acc:.4f}, MV AUROC: {train_mv_auroc:.4f} | {val_mv_auroc:.4f}')
        if args.save_results and args.save_interval > 0 and epoch % args.save_interval == 0:
            save_name = f'SGROUPmodel_{args.dataset}_{args.experiment_label}_Epoch{epoch+continue_from_epoch}_of_{args.n_epochs+continue_from_epoch}'
            torch.save(model.state_dict(), f'model_checkpoints/{args.save_folder}{save_name}.pth')
    
    if args.save_results:
        save_name = f'SGROUPmodel_{args.dataset}_{args.experiment_label}_Epochs{args.n_epochs+continue_from_epoch}_final'
        torch.save(model.state_dict(), f'model_checkpoints/{args.save_folder}{save_name}.pth')

    return model


def generate_encodings(args, model, dataloader, save=True):
    model.eval()
    encodings = []
    with torch.no_grad():
        for X, y in tqdm(dataloader):
            encoding, output, output_lens, predictions = model(X)
            encodings = encodings + [output[i, j].cpu().numpy() for i, len in enumerate(output_lens) for j in range(len)]

    encodings = np.array(encodings)
    if save:
        joblib.dump(encodings, f'results/encodings/{args.experiment_label}_encodings.joblib')
    return encodings

def silhouette_analysis(args, encodings, range_n_clusters=[3,4,5,6,7,8,9,10]):
    all_silhouette_avg_scores = []

    print('-> Performing Silhouette Analysis to determine optimal number of clusters... Num init = 10 Max iter = 5000')
    for n_clusters in tqdm(range_n_clusters):
        clusterer = KMeans(n_clusters=n_clusters, random_state=args.seed, n_init=10, max_iter=5000, init='random').fit(encodings)
        cluster_labels = clusterer.fit_predict(encodings)
        silhouette_avg_score = silhouette_score(encodings, cluster_labels)
        print(f'\t\tFor N={n_clusters} clusters, the average silhouette_score is: {silhouette_avg_score:.4f}')

        all_silhouette_avg_scores.append(silhouette_avg_score)

    silhouette_df = pd.DataFrame({
        'n_clusters': range_n_clusters,
        'silhouette_score': all_silhouette_avg_scores
    })
    print(silhouette_df)

    optimal_n_clusters = silhouette_df.loc[silhouette_df.silhouette_score.idxmax(), 'n_clusters']
    print(f'The optimal number of clusters is: {optimal_n_clusters}!\n')
    return optimal_n_clusters


def fit_clustering_algorithm(args, encodings, save=True):
    print("*** CLUSTERING ENCODINGS WITH THE K-MEANS ALGORITHM ***")
    if args.n_clusters > 0:
        optimal_n_clusters = args.n_clusters
    else:
        optimal_n_clusters = silhouette_analysis(args, encodings)
    clusterer = KMeans(n_clusters=optimal_n_clusters, random_state=args.seed).fit(encodings)
    cluster_labels = clusterer.labels_
    if save:
        joblib.dump(clusterer, f'results/encodings/{args.experiment_label}_clusterer.joblib')
        joblib.dump(cluster_labels, f'results/encodings/{args.experiment_label}_cluster_labels.joblib')
    return clusterer, cluster_labels, optimal_n_clusters


# Optional: project clusters to 2D with t-SNE for visualisation.
# Requires MulticoreTSNE (pip install MulticoreTSNE).
#
# def cluster_projection(args, encodings, cluster_labels, save=True):
#     from MulticoreTSNE import MulticoreTSNE
#     reducer = MulticoreTSNE(n_components=2, n_jobs=8, verbose=1, random_state=args.seed)
#     encoding_projected = reducer.fit_transform(encodings)
#
#     encoding_clusters = np.concatenate((encoding_projected, cluster_labels[:, np.newaxis]), axis=1)
#     projected_df = pd.DataFrame(encoding_clusters, columns=['Dimension_1', 'Dimension_2', 'Cluster_id'])
#
#     if save:
#         joblib.dump(encoding_clusters, f'results/encodings/{args.experiment_label}_encoding_clusters.joblib')
#         cluster_visualisation = sns.scatterplot(
#             x='Dimension_1', y='Dimension_2',
#             data=projected_df,
#             alpha=0.8,
#             palette=sns.color_palette("hls", 10),
#             hue='Cluster_id'
#         )
#         fig = cluster_visualisation.get_figure()
#         fig.savefig(f'results/clustering_results/{args.dataset}_{args.cluster_image_name}.png', bbox_inches='tight')
#
#     return reducer, encoding_projected, projected_df


def run_sgroup(args):
    # Set seeds for reproducibility
    set_seeds(args.seed)

    # Initialise datasets
    df = load_data(args.data_path, args.dataset)

    train_data, val_data, test_data = split_data(args, df)
    train_dataset, val_dataset, test_dataset, train_dataloader, val_dataloader, test_dataloader = initialise_dataset(args, train_data, val_data, test_data)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device} ({torch.cuda.get_device_name(device)})')

    # Initialise model and optimizer
    model = SGROUP_Network(input_dim=len(FEATURES_INCLUDED), hidden_dim=args.embedding_size, device=device)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # Train model
    if args.continue_training:
        checkpoint_path, epoch_number = find_last_checkpoint(args)
        print(f'*** CONTINUING TRAINING FROM CHECKPOINT {checkpoint_path}, epoch {epoch_number} ***')
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

        model = train_model(args, model, train_dataloader, val_dataloader, optimizer, device, continue_from_epoch=epoch_number)
    elif args.model_checkpoint_path == '':
        model = train_model(args, model, train_dataloader, val_dataloader, optimizer, device)
    else:
        model.load_state_dict(torch.load(args.model_checkpoint_path, map_location=device))

    # Create encodings
    encodings = generate_encodings(args, model, val_dataloader)
    clusterer, cluster_labels, optimal_n_clusters = fit_clustering_algorithm(args, encodings)
    # reducer, encoding_projected, projected_df = cluster_projection(args, encodings, cluster_labels, save=True)

    # Map cluster_labels back to original data
    print("*** MAPPING CLUSTER-IDS BACK TO TEST DATA AND SAVING TABLE ***")
    val_data['cluster_id'] = cluster_labels
    val_data.to_csv(f'results/encodings/{args.experiment_label}_val_data_clusters.csv')

if __name__ == '__main__':
    args = parse_args()
    print(args)
    run_sgroup(args)