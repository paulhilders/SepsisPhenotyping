# Prediction-Guided Clustering for Sepsis Phenotyping

This repository contains the code for the paper **"Prediction-guided clustering for sepsis phenotyping - a retrospective cohort analysis"**. The goal of this work is to identify clinically meaningful *trajectory-based sepsis sub-phenotypes* using a prediction-guided representation learning framework, and to evaluate their interpretability, generalisability, and potential practical utility.

This repository provides the modelling and analysis code required to reproduce the methodology described in the manuscript.

## Conceptual Overview
Traditional unsupervised clustering of ICU data often groups patients based on dominant physiological or demographic patterns that may not reflect clinically meaningful sepsis heterogeneity.

To address this, we introduce a *prediction-guided phenotyping framework*:

1. A recurrent encoder learns compact patient representations from 4-hour ICU time-series data.

2. The encoder is guided by multiple clinically relevant prediction objectives.

3. Learned representations are clustered using K-means.

4. Clusters are interpreted using integrated gradients.

5. Practical relevance is explored using a reinforcement learning–based evaluation.

The auxiliary prediction tasks are not intended as stand-alone clinical tools. Instead, they serve as proxy objectives that encourage the encoder to capture clinically relevant disease dynamics before clustering.

-----

## Model Architecture
The model consists of:
* **An LSTM-based encoder**
    * Processes variable-length ICU time series
    * Produces compact patient representations

* **Four auxiliary prediction heads**
    * 90-day mortality
    * Remaining length of stay
    * Next-timestep renal replacement therapy
    * Next-timestep mechanical ventilation

```
Input (36 features x T timesteps)
        │
   LSTM Encoder (3 layers)
        │
   Hidden states (d-dimensional)
        │
   ┌────┼────┬────┐
   │    │    │    │
  MLP  MLP  MLP  MLP
   │    │    │    │
 Mort. LOS  RRT   MV
```

The encoder and prediction heads are trained end-to-end. After convergence, the encoder is frozen and patient representations are clustered using K-means.

-----

## Datasets
The method was developed and validated on:

* **[AmsterdamUMCdb](https://amsterdammedicaldatascience.nl/amsterdamumcdb/)** (development cohort)

* **[MIMIC-IV](https://physionet.org/content/mimiciv/)** (external validation cohort)

Both datasets require credentialed access and data use agreements.
This repository does not contain raw clinical data.

Sepsis-3 criteria were applied within 24 hours of ICU admission. Data were summarised into 4-hour windows as described in the manuscript.

-----

## Repository Structure

<!-- ```
├── data_processing/
│   ├── config.py                  # Feature lists and database configuration
│   └── rescale_utils.py           # Utilities to reverse normalization
│   └── data_processing.ipynb      # Notebook to process the extracted data into datasets fit for use with SGROUP
│
├── mimiciv/sql
│   ├── concepts/                  
│   │   ├── getIVFluids.sql       
│   │   └── getLabValues.sql       
│   │   └── getOthers.sql          
│   │   └── getSepsisCohort.sql    
│   │   └── getVasopressors.sql    
│   │   └── getVitalSigns.sql      
│   └── 1_mergedtable.sql     
│   └── 2_sampledtable.sql  
│   └── 3_sampledtable_combined.sql  
│   └── 4_sampledtable_to_csv.sql  
│
├── SGROUP/
│   ├── experiment_config.py       # Feature, outcome, and treatment definitions
│   ├── icu_dataset.py             # PyTorch Dataset for variable-length ICU stays
│   ├── sgroup_model.py            # LSTM encoder + multi-task MLP predictors
│   ├── utils.py                   # Data loading, splitting, training/validation loops
│   ├── train_sgroup.py            # Model training entry point
│   ├── run_experiment.py          # Post-training evaluation and analysis
│   ├── integrated_gradients.py    # Feature attribution and visualization
│   └── display_cluster_stats.py   # Cluster summary tables
``` -->
```
├── data_processing/
│   ├── config.py                  # Feature lists and database configuration
│   ├── rescale_utils.py           # Utilities to reverse normalization
│   └── data_processing.ipynb      # Notebook to process the extracted data into datasets fit for use with SGROUP
│
├── SGROUP/
│   ├── experiment_config.py       # Feature, outcome, and treatment definitions
│   ├── icu_dataset.py             # PyTorch Dataset for variable-length ICU stays
│   ├── sgroup_model.py            # LSTM encoder + multi-task MLP predictors
│   ├── utils.py                   # Data loading, splitting, training/validation loops
│   ├── train_sgroup.py            # Model training entry point
│   ├── run_experiment.py          # Post-training evaluation and analysis
│   ├── integrated_gradients.py    # Feature attribution and visualization
│   ├── display_cluster_stats.py   # Cluster summary tables
│   └── sankey_diagram.py          # Sankey diagram visualization
```

-----


## Data Preparation

This method was evaluated on two ICU databases:

- **[AmsterdamUMCdb](https://amsterdammedicaldatascience.nl/amsterdamumcdb/)** -- a publicly accessible European ICU database.
- **[MIMIC-IV](https://physionet.org/content/mimiciv/)** -- a large US-based critical care database.

Both databases require a data use agreement. Once access is obtained, the raw data should be processed into a CSV with 4-hour time windows containing the 36 input features listed in `SGROUP/experiment_config.py`. The preprocessing steps are:

1. **Cohort selection** -- Select adult patients meeting Sepsis-3 criteria.
2. **Feature extraction** -- Extract lab values, vital signs, demographics, and treatment variables per 4-hour window.
3. **Outlier removal** -- Replace physiologically implausible values with null.
4. **Forward-fill imputation** -- Carry forward observed values within each ICU stay (up to 6 windows).
5. **Feature and patient exclusion** -- Drop features with >60% missingness; exclude patients with >30% missing values after forward-fill.
6. **Median imputation** -- Fill remaining missing values with population medians.

Most of these steps can be performed using the `data_processing/data_processing.ipynb` notebook.

The processed CSV should be placed at `data_processing/data/SGroup_<dataset>_dataset.csv`, where `<dataset>` is either `mimiciv` or `amsterdamumcdb`.

## Usage

All scripts are run from the `SGROUP/` directory.

### Training

```bash
python train_sgroup.py \
    --dataset amsterdamumcdb \
    --embedding_size 32 \
    --n_epochs 200 \
    --learning_rate 0.01 \
    --batch_size 256 \
    --experiment_label my_experiment \
    --save_folder my_experiment/
```

Key arguments:

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `amsterdamumcdb` | Dataset to use (`amsterdamumcdb` or `mimiciv`) |
| `--embedding_size` | `32` | LSTM hidden dimension |
| `--n_epochs` | `10` | Number of training epochs |
| `--learning_rate` | `0.01` | Adam optimizer learning rate |
| `--batch_size` | `256` | Training batch size |
| `--n_clusters` | `0` | Number of clusters (0 = auto via silhouette analysis) |
| `--test_set_fraction` | `0.15` | Fraction of patients held out for testing |
| `--val_set_fraction` | `0.15` | Fraction of patients held out for validation |
| `--continue_training` | `False` | Resume from the latest checkpoint |

Model checkpoints are saved to `SGROUP/model_checkpoints/<save_folder>/`.

### Evaluation and Analysis

```bash
python run_experiment.py \
    --dataset amsterdamumcdb \
    --embedding_size 32 \
    --experiment_label my_experiment \
    --n_clusters 3
```

This script:
1. Loads a trained model checkpoint.
2. Generates LSTM encodings on the validation (or test) set.
3. Fits a K-Means clusterer on the encodings.
4. Evaluates predictive performance with bootstrap confidence intervals.
5. Computes integrated gradient attributions per cluster.
6. Produces attribution map visualizations.

Results are saved to `SGROUP/results/experiment_results/`.

### Cluster Statistics

```bash
python display_cluster_stats.py --dataset amsterdamumcdb
```

Generates color-coded summary tables showing inter-cluster differences in clinical features, using appropriate statistical tests for binary, normally distributed, and non-normal variables.

## Citation

If you use this code in your research, please cite:

*To be added...*
<!-- ```bibtex
@article{TODO,
  title   = {Prediction-guided clustering for sepsis phenotyping},
  author  = {TODO},
  journal = {TODO},
  year    = {TODO}
}
``` -->