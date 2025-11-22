"""
Data Generation Module for Flow Matching DRE

This module provides various data generation methods for density ratio estimation,
including image-based distributions, two moons dataset, and Gaussian mixtures.
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.utils.data import Subset, Dataset, TensorDataset
from torch.utils.data import ConcatDataset
import os
import numpy as np
from PIL import Image
from sklearn.manifold import TSNE
import umap
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt

# ============================================================================
# Image-based Data Generation
# ============================================================================

def inf_train_gen(img_path, data_size, random_seed=42):
    """
    Generate 2D samples from an image-based probability distribution.
    
    This function treats the image as a probability density map, where darker pixels
    represent higher probability regions. It samples 2D points according to this
    distribution by placing Gaussian kernels at each pixel location and sampling
    from the resulting mixture.
    
    Args:
        img_path (str): Path to the input image file
        data_size (int): Number of samples to generate
        random_seed (int): Random seed for reproducibility (default: 42)
        
    Returns:
        torch.Tensor: Generated samples of shape (data_size, 2) in range [-4, 4]
    """
    def gen_data_from_img(image_mask, train_data_size, random_seed=42):
        def sample_data(train_data_size, random_seed=42):
            np.random.seed(random_seed)
            inds = np.random.choice(
                int(probs.shape[0]), int(train_data_size), p=probs)
            m = means[inds] 
            samples = np.random.randn(*m.shape) * std + m 
            samples = torch.tensor(samples)
            return samples
        img = image_mask
        h, w = img.shape
        xx = np.linspace(-4, 4, w)
        yy = np.linspace(-4, 4, h)
        xx, yy = np.meshgrid(xx, yy)
        xx = xx.reshape(-1, 1)
        yy = yy.reshape(-1, 1)
        means = np.concatenate([xx, yy], 1) # (h*w, 2)
        img = img.max() - img
        probs = img.reshape(-1) / img.sum() 
        std = np.array([8 / w / 2, 8 / h / 2])
        full_data = sample_data(train_data_size)
        return full_data
    image_mask = np.array(Image.open(img_path).rotate(
        180).transpose(0).convert('L'))
    dataset = gen_data_from_img(image_mask, data_size)
    return dataset.float()

def gen_moons(num_samples: int, device="cpu", random_seed=42):
    xraw, _ = make_moons(noise=0.05, n_samples=num_samples, random_state=random_seed)
    # Scale to same domain as checkerboard
    mean = xraw.mean(axis=0)
    std = xraw.std(axis=0) / np.array([np.sqrt(4), np.sqrt(5)])
    xraw = (xraw - mean) / std
    xraw = torch.from_numpy(xraw).float().to(device)
    return xraw


# ============================================================================
# Gaussian Mixture Distribution
# ============================================================================

def get_gaussian_mixture(
    num_samples: int, 
    centers_and_stds = [((-0.15, 0), 0.1), ((0.15, 0), 0.1)],
    rhos = [0.5, 0.5],
):
    """
    Generate samples from a Gaussian mixture model.
    
    Creates samples from a weighted mixture of Gaussian distributions, each with
    its own center and standard deviation. Useful for creating multi-modal
    distributions for testing density ratio estimation.
    
    Args:
        num_samples (int): Total number of samples to generate
        centers_and_stds (list): List of tuples ((center_x, center_y), std)
                                 defining each Gaussian component
        rhos (list): Mixture weights for each component (must sum to 1.0)
        
    Returns:
        torch.Tensor: Generated samples of shape (num_samples, 2)
        
    Raises:
        ValueError: If rhos don't sum to 1 or if lengths don't match
    """
    # Validate inputs
    if sum(rhos) != 1.0:
        raise ValueError("rhos should sum to 1.")
    if len(centers_and_stds) != len(rhos):
        raise ValueError("Length of centers_and_stds should match length of rhos.")
    
    samples = []
    for idx, (c, sigma) in enumerate(centers_and_stds):
        n = int(num_samples * rhos[idx])
        if len(c) != 2 or sigma <= 0:
            raise ValueError("Each center should be a 2D point and each std should be positive.")
        sample = np.random.randn(n, 2) * sigma + np.array(c)
        samples.append(sample)
    samples = np.concatenate(samples, axis=0)
    np.random.shuffle(samples)
    samples = torch.from_numpy(samples).float()
    return samples

def gaussian_mixture_density(
    x: torch.Tensor, 
    centers_and_stds=[((-0.15, 0), 0.1), ((0.15, 0), 0.1)], 
    rhos=[0.5, 0.5]
):
    """
    Compute the probability density of a Gaussian mixture at given points.
    
    Evaluates the density function of a Gaussian mixture model at the specified
    points. This is useful for computing ground truth densities for evaluation
    or as reference distributions in density ratio estimation.
    
    Args:
        x (torch.Tensor): Points to evaluate density at, shape (N, 2)
        centers_and_stds (list): List of tuples ((center_x, center_y), std)
                                 defining each Gaussian component
        rhos (list): Mixture weights for each component
        
    Returns:
        torch.Tensor: Density values at each point, shape (N,)
        
    Note:
        Assumes isotropic Gaussians (same std in both dimensions)
    """
    # Initialize density accumulator
    densities = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)

    for (c, sigma), rho in zip(centers_and_stds, rhos):
        mean = torch.tensor(c, dtype=torch.float32, device=x.device)
        var = sigma ** 2
        norm_const = 1.0 / (2 * np.pi * var)
        diff = x - mean
        exponent = -0.5 * torch.sum(diff**2, dim=1) / var
        densities += rho * norm_const * torch.exp(exponent)
    
    return densities


# ============================================================================
# Two Gaussian Mixture Dataset Class
# ============================================================================

class TwoGauss():
    """
    Dataset class for paired Gaussian mixture distributions.
    
    This class encapsulates two Gaussian mixture distributions (p and q) and provides
    convenient methods for sampling and density evaluation. It's designed for density
    ratio estimation tasks where you need to work with two distinct distributions.

    Attributes:
        centers_and_stds_p (list): Gaussian components for distribution p
        rhos_p (list): Mixture weights for distribution p
        centers_and_stds_q (list): Gaussian components for distribution q
        rhos_q (list): Mixture weights for distribution q
    """
    
    def __init__(
        self,
        centers_and_stds_p,
        rhos_p,
        centers_and_stds_q,
        rhos_q,
    ):
        """
        Initialize paired Gaussian mixture distributions.
        
        Args:
            centers_and_stds_p (list): List of tuples ((center_x, center_y), std) 
                                       for source distribution p
            rhos_p (list): Mixture weights for p (must sum to 1.0)
            centers_and_stds_q (list): List of tuples ((center_x, center_y), std) 
                                       for target distribution q
            rhos_q (list): Mixture weights for q (must sum to 1.0)
        
        Example:
            >>> dataset = TwoGauss(
            ...     centers_and_stds_p=[((-1, 0), 0.2), ((1, 0), 0.2)],
            ...     rhos_p=[0.5, 0.5],
            ...     centers_and_stds_q=[((0, -1), 0.2), ((0, 1), 0.2)],
            ...     rhos_q=[0.5, 0.5]
            ... )
        """
        self.centers_and_stds_p = centers_and_stds_p
        self.rhos_p = rhos_p
        self.centers_and_stds_q = centers_and_stds_q
        self.rhos_q = rhos_q
        
    def sample_p(self, num_samples):
        """
        Sample from source distribution p.
        
        Args:
            num_samples (int): Number of samples to generate
            
        Returns:
            torch.Tensor: Samples from p, shape (num_samples, 2)
        """
        return get_gaussian_mixture(
            num_samples,
            centers_and_stds=self.centers_and_stds_p,
            rhos=self.rhos_p,
        )
    
    def sample_q(self, num_samples):
        """
        Sample from target distribution q.
        
        Args:
            num_samples (int): Number of samples to generate
            
        Returns:
            torch.Tensor: Samples from q, shape (num_samples, 2)
        """
        return get_gaussian_mixture(
            num_samples,
            centers_and_stds=self.centers_and_stds_q,
            rhos=self.rhos_q,
        )
        
    def density_p(self, x):
        """
        Evaluate density of distribution p at given points.
        
        Args:
            x (torch.Tensor): Points to evaluate, shape (N, 2)
            
        Returns:
            torch.Tensor: Density values p(x), shape (N,)
        """
        return gaussian_mixture_density(
            x,
            centers_and_stds=self.centers_and_stds_p,
            rhos=self.rhos_p,
        )
    
    def density_q(self, x):
        """
        Evaluate density of distribution q at given points.
        
        Args:
            x (torch.Tensor): Points to evaluate, shape (N, 2)
            
        Returns:
            torch.Tensor: Density values q(x), shape (N,)
        """
        return gaussian_mixture_density(
            x,
            centers_and_stds=self.centers_and_stds_q,
            rhos=self.rhos_q,
        )
        
    def sample(self, num_samples):
        """
        Generate paired samples from both distributions.
        
        This method is useful for Flow Matching training where you need
        simultaneous samples from both source and target distributions to
        construct optimal transport couplings.
        
        Args:
            num_samples (int): Number of samples from each distribution
            
        Returns:
            tuple: (p_samples, q_samples) where each is torch.Tensor of shape (num_samples, 2)
        """
        p_samples = self.sample_p(num_samples)
        q_samples = self.sample_q(num_samples)
        return p_samples, q_samples
