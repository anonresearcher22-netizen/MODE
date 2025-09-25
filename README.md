# MODE: Mixture of Dynamical Experts

**Anonymous submission for ICLR 2026**

## Overview

This repository implements clustering and forecasting methods that leverage the **local dynamics** and **global dynamics** of data points rather than static features alone. The core contribution is a family of algorithms that simultaneously learn cluster assignments and per-cluster dynamical models, providing both interpretable clustering and accurate dynamics prediction.

## Key Methods

- **MODE-Local** (`mode_local.py`): SINDy-based sparse polynomial dynamics with EM clustering
- **MODE-Global** (`mode_global.py`): Neural mixture of experts with learned gating networks
- **Comprehensive Baselines**: Standard clustering methods (K-means, GMM, spectral) with dynamics evaluation

## Repository Structure

### Core Implementation
- `mode_local.py` - SINDy-EM algorithm with sparse polynomial dynamics
- `mode_global.py` - Neural mixture of experts with PyTorch implementation  
- `metrics.py` - Evaluation framework and comparative analysis tools
- `dataset.py` - Synthetic data generation (bistable, Lotka-Volterra, branching)
- `visualization.py` - Plotting utilities for results and dynamics

### Demonstration Notebooks
- `lokta-volterra_demo.ipynb` - Predator-prey dynamics clustering comparison
- `figure3.ipynb` - Comprehensive benchmark across multiple synthetic datasets
- `branching_demo.ipynb` - Cell differentiation branching process example

### Configuration
- `pyproject.toml` - Dependencies and project configuration
- `poetry.lock` - Exact dependency versions for reproducibility

## Installation and Usage

### Prerequisites
- Python 3.11+
- Poetry for dependency management

### Setup
```bash
git clone git@github.com:anonresearcher22-netizen/MODE
cd MODE
poetry install
poetry run jupyter notebook
```

### Running Experiments
1. **Basic Demo**: Start with `lokta-volterra_demo.ipynb` for a focused comparison
2. **Full Benchmark**: Run `figure3.ipynb` for comprehensive results across datasets
3. **Advanced Example**: Explore `branching_demo.ipynb` for complex dynamics

## Key Features

### Methodological Contributions
- **Interpretable Models**: Sparse polynomial or neural expert representations
- **Unified Framework**: Consistent evaluation across clustering quality and dynamics prediction
- **Scalable Implementation**: Efficient EM algorithms with optional GPU acceleration

### Evaluation Metrics
- **Clustering Quality**: ARI, NMI, silhouette scores with label mapping
- **Dynamics Prediction**: MSE on held-out derivatives, trajectory rollout error
- **Interpretability**: Sparsity patterns in discovered polynomial terms

### Synthetic Data Generators
- **Bistable Systems**: Multiple attractor dynamics with regime switching
- **Lotka-Volterra**: Predator-prey cycles with parameter variations  
- **Branching Processes**: Cell differentiation with trajectory bifurcations

## Technical Details

The methods address the core challenge of learning dynamics-based clusters by:
1. **Joint Optimization**: Simultaneously fitting cluster assignments and per-cluster dynamics
2. **Regularization**: Sparsity constraints (L1) for interpretable polynomial models
3. **Robustness**: Handling noise through probabilistic assignments and regularization
4. **Scalability**: Efficient implementations with batch processing and GPU support

## Dependencies

Core scientific computing stack with optional deep learning:
- NumPy, SciPy, scikit-learn, pandas
- Matplotlib, seaborn for visualization  
- PyTorch (optional, for neural variants)
- Jupyter ecosystem for interactive exploration

---

**Note**: This is an anonymous repository for peer review. All identifying information has been removed.
