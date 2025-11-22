import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import time
from model import ODEFunc, Flow_Matching
import os
import matplotlib.pyplot as plt
import wandb
import math
import transformers
import model


# ============================================================================
# Flow Matching Training
# ============================================================================

def train_FM_OT(
    flow: Flow_Matching,
    p_tensor,
    q_tensor,
    num_epochs,
    lr,
    batch_size,
    save_path,
    device,
    weight_decay=0.0,
    log_freq=2000,
):
    """
    Train Flow Matching model to learn the optimal transport map from p to q.
    
    This function trains a continuous normalizing flow using the Flow Matching objective.
    It learns a vector field v_t(x) such that flowing samples from distribution p along
    this field produces samples from distribution q. The training uses optimal transport
    (OT) interpolation between the two distributions.
    
    
    Args:
        flow (Flow_Matching): Flow Matching model to train
        p_tensor (torch.Tensor): Samples from source distribution p, shape (N, data_dim)
        q_tensor (torch.Tensor): Samples from target distribution q, shape (M, data_dim)
        num_epochs (int): Number of training epochs
        lr (float): Learning rate for Adam optimizer
        batch_size (int): Batch size for training
        save_path (str): Path to save trained model checkpoint
        device: Device to run training on ('cpu' or 'cuda')
        weight_decay (float): L2 regularization coefficient (default: 0.0)
        log_freq (int): Frequency of logging progress (default: 2000)
    
    Returns:
        None (saves model to save_path)
    """
    # Initialize optimizer with weight decay for regularization
    optimizer = torch.optim.Adam(flow.parameters(), lr=lr, weight_decay=weight_decay)
    flow.train()
    hk = flow.h_k
    loss_func = F.mse_loss
    time_start = time.time()
    for epoch in range(num_epochs):
        # Sample random batches from both distributions
        # This creates random OT couplings between p and q
        p_batch = p_tensor[torch.randint(0, p_tensor.size(0), (batch_size,))].to(device)
        q_batch = q_tensor[torch.randint(0, q_tensor.size(0), (batch_size,))].to(device)
        
        # Sample random time points t ~ Uniform[0, h_k]
        t = torch.rand((batch_size, 1), device=device) * hk
        x_t = (1 - t / hk) * p_batch + (t / hk) * q_batch
        v_target = (q_batch - p_batch) / hk
        
        # Training step: minimize ||v_θ(x_t, t) - v_target||^2
        optimizer.zero_grad()
        loss = loss_func(flow.model(x_t, t), v_target)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % log_freq == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.5f}, Time: {time.time() - time_start:.2f}s")
            time_start = time.time()
        wandb.log({"loss": loss.item(), "epoch": epoch})

    # Save model checkpoint
    sdict = {
        "model": flow,
        "optimizer": optimizer.state_dict(),
    }
    torch.save(sdict, save_path)
    print(f"Model saved to {save_path}")
    
    
def train_FM_OT_infinite(
    flow: Flow_Matching,
    dataset,
    epochs,
    lr,
    batch_size,
    path,
    device,
    log_freq=2000,
):
    """
    Train Flow Matching model with streaming/infinite dataset.
    
    Similar to train_FM_OT but designed for datasets that can generate samples
    on-the-fly rather than using pre-computed finite tensors.
    
    Args:
        flow (Flow_Matching): Flow Matching model to train
        dataset: Dataset object with a sample(batch_size) method that returns
                 (p_batch, q_batch) tuple of samples from source and target distributions
        epochs (int): Number of training epochs
        lr (float): Learning rate for Adam optimizer
        batch_size (int): Batch size for training
        path (str): Path to save trained model checkpoint
        device: Device to run training on ('cpu' or 'cuda')
        log_freq (int): Frequency of logging progress (default: 2000)
    
    Returns:
        None (saves model to path)
    """
    # Initialize optimizer (no weight decay in this version)
    optimizer = torch.optim.Adam(flow.parameters(), lr=lr)
    flow.train()
    hk = flow.h_k
    loss_func = F.mse_loss
    time_start = time.time()
    
    for epoch in range(epochs):
        # Generate fresh samples from the dataset for each epoch
        # This allows for infinite/streaming data without storing all samples
        p_batch, q_batch = dataset.sample(batch_size)
        p_batch = p_batch.to(device)
        q_batch = q_batch.to(device)

        # Sample random time points t ~ Uniform[0, h_k]
        t = torch.rand((batch_size, 1), device=device) * hk
        x_t = (1 - t / hk) * p_batch + (t / hk) * q_batch
        v_target = (q_batch - p_batch) / hk
            
        optimizer.zero_grad()
        loss = loss_func(flow.model(x_t, t), v_target)
        loss.backward()
        optimizer.step()
            
        if (epoch + 1) % log_freq == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.5f}, Time: {time.time() - time_start:.2f}s")
            time_start = time.time()
        wandb.log({"loss": loss.item(), "epoch": epoch})

    sdict = {
        "model": flow,
        "optimizer": optimizer.state_dict(),
    }
    torch.save(sdict, path)
    print(f"Model saved to {path}")
    

# ============================================================================
# DRE Training
# ============================================================================

def dre_update(
    dre,
    traj_batch,
    timesteps,
    timesteps_reversed,
    int_method,
    device,
    optimizer,
    scheduler=None,
):
    """
    Perform a single DRE training update step.
    
    This function computes the DRE loss over a batch of trajectories and updates
    the time score network parameters using backpropagation.
    
    Args:
        dre (MLPTimeScoreNet): Time score network to train
        traj_batch (torch.Tensor): Batch of trajectory samples, shape (num_timesteps, batch_size, data_dim)
        timesteps (torch.Tensor): Time points corresponding to traj_batch
        timesteps_reversed (torch.Tensor): Reversed time points for backward integration
        int_method (str): Integration method to use ('rk38', rk4')
        device: Device to run computation on
        optimizer: Optimizer for updating dre parameters
        scheduler: Learning rate scheduler (optional)
    
    Returns:
        float: Computed loss value for the update step
    """
    loss_forward = model.timescorenet_interval_odeint(
        dre,
        traj_batch,
        timesteps,
        int_method,
        reverse=False,
        device=device,
    )
    loss_backward = model.timescorenet_interval_odeint(
        dre,
        traj_batch,
        timesteps_reversed,
        int_method,
        reverse=True,
        device=device,
    )
    loss = loss_forward + loss_backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return loss.item()