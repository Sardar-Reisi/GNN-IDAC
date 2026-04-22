# GNN-IDAC: Graph Neural Networks for Infinite Dilution Activity Coefficient Prediction

**CHE500 Final Project** - University of Waterloo

## Overview

This project implements a Graph Neural Network (GNN) approach to predict **Infinite Dilution Activity Coefficients (IDAC)** for molecular mixtures. The model is adapted from the work of Sanchez Medina et al. (2022) and applies deep learning techniques to chemical engineering problems.

## Project Description

Infinite dilution activity coefficients are critical thermodynamic properties used in chemical engineering for:
- Mixture design and optimization
- Separation processes
- Chemical equilibrium calculations

Traditionally, these values are computed using complex thermodynamic models or experimental measurements. This project explores using **Graph Neural Networks** to learn molecular representations directly from chemical structure and predict IDAC values more efficiently.

### Key Features

- **Molecular Graph Representation**: Converts SMILES strings to molecular graphs using RDKit
- **Custom GNN Architecture**: Implements multi-layer graph convolutions with attention mechanisms
- **Hyperparameter Optimization**: Tests 32 different model configurations
- **Data Processing Pipeline**: Includes data loading, scaling, and PyTorch DataLoader creation
- **Comprehensive Evaluation**: Tracks metrics across all experiments and identifies best-performing model

## Project Structure

```
├── data/                          # Dataset files
│   ├── components.csv            # Molecular components
│   ├── mixtures.csv              # Mixture compositions  
│   ├── dataset_to_train.csv      # Training data
│   └── dataloaders/              # Cached PyTorch dataloaders
│
├── experiments/                   # Experiment results
│   ├── 00_configs/               # 32 model configurations
│   └── 01-32/                    # Results for each experiment
│       ├── XX_gnn_idac.pth       # Trained model
│       ├── XX_metrics.json       # Performance metrics
│       └── plots/                # Training visualizations
│
├── src/                          # Source code
│   ├── GNN_architectures.py      # GNN model definitions
│   ├── mol2graph.py              # Molecular graph conversion
│   ├── train_eval_test.py        # Training and evaluation loops
│   └── utilities.py              # Helper functions
│
├── notebooks/                    # Jupyter notebooks
│   ├── 01_make_dataset.ipynb     # Data preparation
│   └── 02_PCA.ipynb              # Principal component analysis
│
├── train_model.py               # Main training script
├── run_all_experiments.py        # Automated experiment runner
├── find_best_model.py            # Best model identification
└── test_model.py                 # Model testing
```

## Model Architecture

The GNN model uses:
- **Graph Convolutional Layers**: Process molecular structure
- **Attention Mechanisms**: Learn importance-weighted features
- **Global Pooling**: Aggregate node-level features to molecule level
- **MLP Decoder**: Final prediction layer

## Usage

### Training

Train a single model:
```bash
python train_model.py 01  # Train config 01
```

Run all experiments:
```bash
python run_all_experiments.py
```

### Testing

Evaluate the best model:
```bash
python find_best_model.py
python test_model.py
```

### Data Preparation

Create datasets:
```bash
python make_dataloaders.py
```

## Results

The best-performing model (Config 16) achieves a mean test MSE of **0.0266**, demonstrating the effectiveness of GNNs for IDAC prediction.

Performance across all 32 configurations is logged in `best_model_summary.json`.

## Technical Details

For complete methodology, architecture specifications, and experimental results, please refer to `report_final.pdf`.

## Dependencies

- PyTorch & PyTorch Geometric
- RDKit
- NumPy, Pandas, Scikit-learn
- Matplotlib

See `requirements.txt` or environment files for full dependencies.

## References

Sanchez Medina, E. I., Linke, S., Stoll, M., & Sundmacher, K. (2022). Graph neural networks for the prediction of infinite dilution activity coefficients. *Digital Discovery*, 1(3), 216-225. https://doi.org/10.1039/D1DD00037C

---

*This project was completed as the final project for CHE500 (Special Topics in Chemical Engineering - Introduction to Data Science and Machine Learning) at the University of Waterloo.*
