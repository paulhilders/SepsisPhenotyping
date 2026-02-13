"""
Run a full SGROUP experiment: load a trained checkpoint, cluster encodings,
evaluate predictive performance on internal/external data, and generate
integrated-gradient attribution maps.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from torch.utils.data import DataLoader
from pathlib import Path
import joblib

from sklearn.cluster import KMeans

from experiment_config import *
from icu_dataset import *
from sgroup_model import *
from utils import *
from train_sgroup import *
from integrated_gradients import *


def parse_args():
    """Parse command-line arguments for the experiment script."""
    parser = argparse.ArgumentParser(description='Training script for sepsis patient phenotyping')

    # Numerical arguments
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for training')
    parser.add_argument('--embedding_size', type=int, default=32, help='Size of the embeddings')
    parser.add_argument('--n_epochs', type=int, default=10, help='Number of epochs for training')
    parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning rate for the optimizer')
    parser.add_argument('--test_set_fraction', type=float, default=0.15, help='Fraction of the dataset to use for testing')
    parser.add_argument('--val_set_fraction', type=float, default=0.15, help='Fraction of the dataset to use for validation')
    parser.add_argument('--save_interval', type=int, default=5, help='Number of epochs between each checkpoint save')
    parser.add_argument('--n_clusters', type=int, default=3, help='Desired number of clusters')

    # Categorical/textual arguments
    parser.add_argument('--dataset', type=str, choices=['mimiciv', 'amsterdamumcdb'], default='amsterdamumcdb', help='Which dataset to use during training')
    parser.add_argument('--val_data', type=str, choices=['val', 'test'], default='val', help='Which data source to use for validation and clusterer fitting')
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


def initialize_dataloader(args, df, dataset='mimiciv'):
    """Wrap a DataFrame in an ICUDataset and DataLoader."""
    def custom_collate_fn(batch):
        X, y = list(zip(*batch))
        return X, y
    
    unique_id = UNIQUE_ID_DICT[dataset]
    dataset = ICUDataset(df, FEATURES_INCLUDED, OUTCOMES_INCLUDED, unique_stay_id=unique_id)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=custom_collate_fn)
    return dataset, dataloader


def fit_clustering_algorithm(args, encodings, silhouette=True):
    """Fit KMeans, optionally selecting k via silhouette analysis."""
    print("*** CLUSTERING ENCODINGS WITH THE K-MEANS ALGORITHM ***")
    if not silhouette:
        print("Using arguments to determine optimal number of clusters...")
        optimal_n_clusters = args.n_clusters
    else:
        print("Using silhouette analysis to determine optimal number of clusters...")
        optimal_n_clusters = silhouette_analysis(args, encodings)

    clusterer = KMeans(n_clusters=optimal_n_clusters, random_state=args.seed).fit(encodings)
    cluster_labels = clusterer.labels_

    joblib.dump(clusterer, f'results/experiment_results/{args.experiment_label}_clusterer.joblib')
    joblib.dump(cluster_labels, f'results/experiment_results/{args.experiment_label}_cluster_labels.joblib')
    
    return clusterer, cluster_labels, optimal_n_clusters


def run_experiment(args):
    """End-to-end experiment: encode, cluster, evaluate, and attribute."""
    set_seeds(args.seed)

    # Checkpoint used for the paper results
    model_checkpoint_path = 'model_checkpoints/aumcdb_main_Emb32/SGROUPmodel_amsterdamumcdb__Epoch168_of_200.pth'

    data_path = '../data_processing/data'
    main_data_label = args.dataset
    ext_data_label = 'mimiciv' if main_data_label == 'amsterdamumcdb' else 'amsterdamumcdb'
    df_main = load_data(data_path, main_data_label)
    df_ext = load_data(data_path, ext_data_label)

    # Split data into train, validation and test sets
    train_data, val_data, test_data = split_data(args, df_main)
    train_dataset, val_dataset, test_dataset, train_dataloader, val_dataloader, test_dataloader = initialise_dataset(args, train_data, val_data, test_data)
    ext_dataset, ext_dataloader = initialize_dataloader(args, df_ext, dataset=ext_data_label)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device} ({torch.cuda.get_device_name(device)})')

    # Initialise model and optimizer
    model = SGROUP_Network(input_dim=len(FEATURES_INCLUDED), hidden_dim=args.embedding_size, device=device)
    print(f"Loading model: {model_checkpoint_path}")
    checkpoint = torch.load(model_checkpoint_path, weights_only=True, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()

    # Create encodings
    val_data = val_data if args.val_data == 'val' else test_data
    val_dataloader = val_dataloader if args.val_data == 'val' else test_dataloader
    main_val_encodings = generate_encodings(args, model, val_dataloader)
    ext_encodings = generate_encodings(args, model, ext_dataloader)

    print("*** CLUSTERING ENCODINGS ***")
    # Create clusterer
    print(f'Creating clusterer with {main_data_label} {args.val_data} data...')
    clusterer, cluster_labels, optimal_n_clusters = fit_clustering_algorithm(args, main_val_encodings, silhouette=False)
    
    print(f'Optimal number of clusters: {optimal_n_clusters}')
    val_data_clusters = val_data.copy()
    val_data_clusters['cluster_id'] = cluster_labels
    val_data_clusters.to_csv(f'results/experiment_results/{args.experiment_label}_main_validation_data_clusters.csv')

    # Apply clusterer to external data
    print(f'Clustering {ext_data_label} encodings...')
    ext_cluster_labels = clusterer.predict(ext_encodings)
    ext_data_clusters = df_ext.copy()
    ext_data_clusters['cluster_id'] = ext_cluster_labels

    # Predictive performance evaluation
    print("*** MAPPING CLUSTER-IDS BACK TO TEST DATA AND SAVING TABLE ***")
    df_ext['cluster_id'] = ext_cluster_labels
    df_ext.to_csv(f'results/encodings/{args.experiment_label}_ext_data_clusters.csv')

    print('Train performance...')
    val_loss, val_acc, val_auroc, val_mse, val_rrt_acc, val_rrt_auroc, val_mv_acc, val_mv_auroc = validate_one_epoch(model, train_dataloader, device)
    print(f'Validation loss: {val_loss:.4f}, accuracy: {val_acc:.4f}, MortAUROC: {val_auroc:.4f}, MSE: {val_mse:.4f}, RRT accuracy: {val_rrt_acc:.4f}, RRT auroc: {val_rrt_auroc:.4f}, MV accuracy: {val_mv_acc:.4f}, MV auroc: {val_mv_auroc:.4f}')

    print('Validation performance...')
    val_loss, val_acc, val_auroc, val_mse, val_rrt_acc, val_rrt_auroc, val_mv_acc, val_mv_auroc = validate_one_epoch(model, val_dataloader, device)
    print(f'Validation loss: {val_loss:.4f}, accuracy: {val_acc:.4f}, MortAUROC: {val_auroc:.4f}, MSE: {val_mse:.4f}, RRT accuracy: {val_rrt_acc:.4f}, RRT auroc: {val_rrt_auroc:.4f}, MV accuracy: {val_mv_acc:.4f}, MV auroc: {val_mv_auroc:.4f}')

    print('Test performance...')
    val_loss, val_acc, val_auroc, val_mse, val_rrt_acc, val_rrt_auroc, val_mv_acc, val_mv_auroc = validate_one_epoch(model, test_dataloader, device)
    print(f'Validation loss: {val_loss:.4f}, accuracy: {val_acc:.4f}, MortAUROC: {val_auroc:.4f}, MSE: {val_mse:.4f}, RRT accuracy: {val_rrt_acc:.4f}, RRT auroc: {val_rrt_auroc:.4f}, MV accuracy: {val_mv_acc:.4f}, MV auroc: {val_mv_auroc:.4f}')

    val_auroc_pooled = validate_one_epoch_auroc_pooled(model, test_dataloader, device)
    print(f"Pooled AUROC:     {val_auroc_pooled:.4f}")
    metrics, ci = validate_one_epoch_CI(model, test_dataloader, device)
    print(metrics)
    print(ci)

    print('External performance...')
    val_loss, val_acc, val_auroc, val_mse, val_rrt_acc, val_rrt_auroc, val_mv_acc, val_mv_auroc = validate_one_epoch(model, ext_dataloader, device)
    print(f'Validation loss: {val_loss:.4f}, accuracy: {val_acc:.4f}, MortAUROC: {val_auroc:.4f}, MSE: {val_mse:.4f}, RRT accuracy: {val_rrt_acc:.4f}, RRT auroc: {val_rrt_auroc:.4f}, MV accuracy: {val_mv_acc:.4f}, MV auroc: {val_mv_auroc:.4f}')
    ext_metrics, ext_ci = validate_one_epoch_CI(model, ext_dataloader, device, n_bootstrap=100)
    print(ext_metrics)
    print(ext_ci)

    # Integrated gradients
    print("*** GENERATING ATTRIBUTION MAPS WITH INTEGRATED GRADIENTS ***")
    print('Using Main data...')
    main_all_attributions, main_aggregated_attributions = compute_ig_results(args, model, val_data, val_dataloader, device)
    print_cluster_summary_table(val_data_clusters, optimal_n_clusters, FEATURES_INCLUDED, OUTCOMES_INCLUDED, divergence_mode='one_to_many')
    visualize_ig_results(args, val_data_clusters, main_all_attributions, main_aggregated_attributions, optimal_n_clusters, results_folder='experiment_results', prefix='MainValData')


    print('Using External data...')
    ext_all_attributions, ext_aggregated_attributions = compute_ig_results(args, model, df_ext, ext_dataloader, device)
    print_cluster_summary_table(ext_data_clusters, optimal_n_clusters, FEATURES_INCLUDED, OUTCOMES_INCLUDED, divergence_mode='one_to_many')
    visualize_ig_results(args, ext_data_clusters, ext_all_attributions, ext_aggregated_attributions, optimal_n_clusters, results_folder='experiment_results', prefix='ExtData')

    results = {
        'optimal_n_clusters': optimal_n_clusters,
        'val_data_clusters': val_data_clusters,
        'main_all_attributions': main_all_attributions,
        'main_aggregated_attributions': main_aggregated_attributions,
        'features': FEATURES_INCLUDED,
        'outcomes': OUTCOMES_INCLUDED,
        'args': args
    }
    joblib.dump(results, f"results/experiment_results/{args.experiment_label}_results_config.joblib")


if __name__ == '__main__':
    args = parse_args()
    run_experiment(args)