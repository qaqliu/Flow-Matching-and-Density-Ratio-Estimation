# Flow Matching and Density Ratio Estimation 

This project implements **Flow Matching (FM)** and **Density Ratio Estimation (DRE)** by learning density ratios along trajectories generated from continuous flow model.

## Overview

Flow Matching learns continuous transport map between probability distributions by training neural networks to parameterize velocity fields. This project demonstrates:

1. **Flow Matching Training**: Learn optimal transport maps between source and target distributions
2. **Trajectory Generation**: Generate sample trajectories along learned flows
3. **Density Ratio Estimation**: Train time-score networks to estimate density ratios along trajectories

### Key Features

- **Flow Matching** with OT interpolation
- **Time Score Networks** for Density Ratio Estimation
- **Experiment tracking**: Weights & Biases integration
- **Visualization tools**: Trajectory plots and density ratio heatmaps

## Project Structure

```
FM_DRE/
├── src/
│   ├── __init__.py           # Package initialization
│   ├── get_data.py           # Data generation utilities
│   ├── model.py              # Flow Matching & DRE models
│   ├── training.py           # Training functions
│   └── visualize.py          # Visualization utilities
├── configs/
│   ├── moon_to_checkerboard.yaml  # Moon to Checkerboard experiment config
│   └── two_gauss.yaml             # Two Gaussians experiment config
├── moon_to_checkerboard.py   # Main script: Moon to Checkerboard
├── two_gauss.py              # Main script: Gaussian mixtures
├── img_checkerboard.png      # Checkerboard image for sampling
├── pictures/                 # Example outputs (committed to repo)
├── results/                  # Generated results (gitignored)
├── chkpts/                   # Model checkpoints (gitignored)
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
└── README.md                # This file
```

##  Quick Start

### 1. Installation

**Step 1: Install PyTorch**

First, install PyTorch according to your system configuration. Visit [PyTorch Get Started](https://pytorch.org/get-started/locally/) and choose the appropriate command:

```bash
# Example for CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Example for CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Example for Apple Silicon (M1/M2/M3)
pip install torch torchvision
```

**Step 2: Install other dependencies**

```bash
pip install -r requirements.txt
```

### 2. Run Experiments

#### Experiment 1: Two Gaussian Mixtures

Transform samples between two Gaussian mixture distributions:

```bash
python two_gauss.py --config configs/two_gauss.yaml
```


#### Experiment 2: Moon to Checkerboard

Transform Two Moons distribution into a Checkerboard pattern:

```bash
python moon_to_checkerboard.py --config configs/moon_to_checkerboard.yaml
```
##  Results

### Two Gaussian Mixtures

<p align="center">
  <img src="pictures/two_gauss_dre_results.png" width="600"/>
</p>

The experiment transforms between two Gaussian mixture distributions and estimates their density ratio.

### Moon to Checkerboard

<p align="center">
  <img src="pictures/moon_to_checkerboard_trajectory.png" width="800"/>
</p>

Forward and reverse trajectories showing the transformation between Two Moons and Checkerboard distributions.

<p align="center">
  <img src="pictures/moon_to_checkerboard_dre.png" width="500"/>
</p>

Density ratio estimates visualized as a heatmap (log-ratio scale).

## Configuration

All experiments are configured via YAML files in the `configs/` directory. Key parameters:

### Flow Matching Model
```yaml
fm_model:
  hidden: [128, 128, 128]    # Hidden layer dimensions
  h_k: 1.0                    # Time horizon
  h_steps: 8                 # Number of discretization steps
  activation: 'softplus'          # Activation function
```

### DRE Model
```yaml
dre_model:
  hidden: [128, 128]          # Hidden layer dimensions
  activation: 'softplus'          # Activation function

dre_training:
  epochs: 10000               # Training epochs
  batch_size: 512             # Batch size
  lr: 0.0001                  # Learning rate
  int_method: 'rk4'           # Integration method (rk4/rk38)
```

## Method Overview

### Flow Matching

Flow Matching learns a time-dependent vector field $v_t(x)$ that transports samples from source distribution $p$ to target distribution $q$. The training objective is:

$$\mathcal{L} = \mathbb{E}_{x_0 \sim p, x_1 \sim q, t \sim U[0,1]} \left[ \| v_\theta(x_t, t) - (x_1 - x_0) / h \|^2 \right]$$

where $x_t = (1 - t/h)x_0 + (t/h)x_1$ is the optimal transport interpolation.

### Density Ratio Estimation

The DRE network learns a "time score" $s_t(x)$ representing the instantaneous rate of change of the log density ratio:

$$s_t(x) = \frac{d}{dt} \log r_t(x)$$

By integrating along trajectories, we obtain the total log density ratio:

$$\log r(x) = \int_0^1 s_t(x) \, dt$$

## Core Components

### Models (`src/model.py`)
- `ODEFunc`: Neural network parameterizing the velocity field
- `Flow_Matching`: ODE integration wrapper for flow matching
- `MLPTimeScoreNet`: Time-conditioned network for DRE

### Data Generation (`src/get_data.py`)
- `gen_moons`: Two Moons dataset
- `inf_train_gen`: Image-based distributions
- `get_gaussian_mixture`: Gaussian mixture sampling
- `TwoGauss`: Paired Gaussian mixture class

### Training (`src/training.py`)
- `train_FM_OT`: Flow Matching training with optimal transport
- `train_FM_OT_infinite`: Streaming dataset version
- `dre_update`: DRE training step

### Visualization (`src/visualize.py`)
- `visualize_trajactory`: Plot forward and reverse trajectories


---

**Note**: This project requires GPU acceleration for efficient training. CPU mode is supported but significantly slower.
