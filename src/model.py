"""
Model Architectures for Flow Matching DRE

This module contains:
1. Flow Matching models (ODEFunc, Flow_Matching) for learning vector fields
2. Time Score Network (MLPTimeScoreNet) for density ratio estimation
3. Integration utilities for ODE solving
"""

import torch
import torch.nn as nn
from torch import Tensor
import torchdiffeq as tdeq
import numpy as np
import torch.nn.functional as F

# ============================================================================
# Flow Matching Models
# ============================================================================

class ODEFunc(nn.Module):
    """
    Neural network parameterizing the vector field for Flow Matching.
    
    This network learns the velocity field v_t(x) that defines the continuous
    normalizing flow. It can optionally take time as an additional input to
    model time-dependent dynamics.
    
    Architecture:
        - Fully connected MLP with configurable hidden layers
        - Optional time conditioning via concatenation
        - Maps from data space back to data space
    """
    
    def __init__(
        self, 
        data_dim=2,               # Input data dimension 
        layer_config=[128, 128, 128], # List of hidden layer sizes
        activation='relu',         # Activation function type
        use_time=False,           # Whether to condition on time
    ):
        """
        Initialize the ODE function network.
        
        Args:
            data_dim (int): Dimension of the data space
            layer_config (list): List of hidden layer dimensions
            activation (str): Activation function ('relu', 'softplus', or 'silu')
            use_time (bool): If True, concatenate time to input
        """
        super(ODEFunc, self).__init__()
        self.use_time = use_time
        layers = []
        
        # Construct full layer configuration: input -> hidden -> output
        # If use_time=True, input dimension is data_dim + 1 (for time)
        if not use_time:
            layer_config = (data_dim,) + tuple(layer_config) + (data_dim,)
        else:
            layer_config = (data_dim + 1,) + tuple(layer_config) + (data_dim,)
        
        # Build MLP layers
        for i, (in_dim, out_dim) in enumerate(zip(layer_config[:-1], layer_config[1:])):
            layers.append(nn.Linear(in_dim, out_dim))
            if i < len(layer_config) - 2:
                if activation == 'relu':#softplus
                    layers.append(nn.ReLU())
                elif activation == 'softplus':
                    layers.append(nn.Softplus(beta=20))
                elif activation == 'silu':
                    layers.append(nn.SiLU())
                else:
                    raise ValueError(f'Do not support activation layer {activation}')
        self.layers = nn.Sequential(*layers)
                
    def forward(self, x, t):
        """
        Compute the vector field at position x and time t.
        
        Args:
            x (torch.Tensor): Batch of positions, shape (batch_size, data_dim)
            t (float or torch.Tensor): Time value(s)
            
        Returns:
            torch.Tensor: Vector field values, shape (batch_size, data_dim)
        """
        if self.use_time:
            t_in = t * torch.ones(x.size(0), 1, device=x.device, dtype=x.dtype)
            x = torch.cat([x, t_in], dim=1)
        x = self.layers(x)
        return x
    
class Flow_Matching(nn.Module):
    """
    Flow Matching wrapper for ODE integration.
    
    This class wraps an ODEFunc network and provides methods for:
    1. Forward evaluation of the vector field
    2. Integration along the flow (push forward operation)
    3. Interface with torchdiffeq ODE solvers
    """
    
    def __init__(
        self,
        odefunc: ODEFunc,
        h_k=1.0,  # Time interval length for integration
    ):
        """
        Initialize Flow Matching model.
        
        Args:
            odefunc (ODEFunc): Neural network parameterizing the vector field
            h_k (float): Integration time step size (default: 1.0)
        """
        super(Flow_Matching, self).__init__()
        self.model = odefunc
        self.h_k = h_k

    def forward(self, x, t=0.0):
        """
        Evaluate the vector field at given position and time.
        
        Args:
            x (torch.Tensor): Positions, shape (batch_size, data_dim)
            t (float): Time value (default: 0.0)
            
        Returns:
            torch.Tensor: Vector field values
        """
        return self.model(x, t)

    def _rhs(self, t, x):
        """
        Right-hand side function for ODE solver.
        
        This method is called by torchdiffeq during integration.
        Computes dx/dt = v_t(x) where v_t is the learned vector field.
        
        Args:
            t (float): Current time
            x (torch.Tensor): Current state
            
        Returns:
            torch.Tensor: Time derivative dx/dt
        """
        vfield = self.model(x, t)
        return vfield
    
    def push_forward(
        self, 
        x0, 
        t=0.0, 
        reverse=False, 
        full_traj=False, 
        h_steps=3, 
        num_int_pts=1, 
        rtol=1e-5, 
        atol=1e-5, 
        ode_solver='dopri5'
    ):
        """
        Integrate the ODE to push samples forward (or backward) in time.
        
        Solves dx/dt = v_t(x) from t to t+h_k to transform samples along the flow.
        This is used to:
        1. Generate samples by flowing from noise to data
        2. Compute trajectories for density ratio estimation
        
        Args:
            x0 (torch.Tensor): Initial positions, shape (batch_size, data_dim)
            t (float): Starting time (default: 0.0)
            reverse (bool): If True, integrate backward in time
            full_traj (bool): If True, return full trajectory; else just endpoint
            h_steps (int): Number of coarse time steps
            num_int_pts (int): Number of integration points per step
            rtol (float): Relative tolerance for ODE solver
            atol (float): Absolute tolerance for ODE solver
            ode_solver (str): ODE solver method (e.g., 'dopri5', 'rk4')
            
        Returns:
            torch.Tensor: 
                - If full_traj=False: Final positions at time t+h_k, shape (batch_size, data_dim)
                - If full_traj=True: Trajectory at coarse steps, shape (h_steps+1, batch_size, data_dim)
        """
        # Define integration time interval
        t_start, t_end = float(t), float(t) + float(self.h_k)
        t_grid = torch.linspace(
            t_start, t_end, h_steps * num_int_pts + 1, dtype=x0.dtype, device=x0.device
        )
        
        # Reverse time for backward integration
        if reverse:
            t_grid = t_grid.flip(0)
        
        B, D = x0.shape
        logdet0 = torch.zeros(B, device=x0.device, dtype=x0.dtype)
        jac0 = torch.zeros(B, device=x0.device, dtype=x0.dtype)

        # Solve ODE using torchdiffeq
        xT= tdeq.odeint(
            self._rhs, x0, t_grid, method=ode_solver, rtol=rtol, atol=atol
        )

        if full_traj:
            # Return trajectory at coarse time steps only
            indices = torch.arange(0, h_steps * num_int_pts + 1, num_int_pts, device=x0.device)
            return xT[indices]
        else:
            # Return only the final state
            return xT[-1]

import torch
from torch import nn, Tensor

# ============================================================================
# Density Ratio Estimation (DRE) Models
# ============================================================================

class ConcatLinear(nn.Module):
    """
    Linear layer with time concatenation.
    
    Concatenates input features with time embedding before applying linear transformation.
    Used as building blocks for time-conditioned networks.
    """
    
    def __init__(self, input_dim: int, time_dim: int, output_dim: int, activation=None):
        """
        Initialize concatenation layer.
        
        Args:
            input_dim (int): Dimension of input features
            time_dim (int): Dimension of time embedding
            output_dim (int): Dimension of output features
            activation: Optional activation function to apply
        """
        super(ConcatLinear, self).__init__()
        self.linear = nn.Linear(input_dim + time_dim, output_dim)
        self.activation = activation

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """
        Forward pass with time concatenation.
        
        Args:
            x (Tensor): Input features, shape (batch_size, input_dim)
            t (Tensor): Time embedding, shape (batch_size, time_dim)
            
        Returns:
            Tensor: Output features, shape (batch_size, output_dim)
        """
        # Concatenate input and time along feature dimension
        xt = torch.cat([x, t], dim=-1) 
        out = self.linear(xt)

        if self.activation is not None:
            out = self.activation(out)

        return out
    

class Linear(nn.Module):
    """
    Simple linear layer wrapper with optional activation.
    
    Provides a consistent interface with ConcatLinear for building MLPs.
    """
    
    def __init__(self, input_dim: int, output_dim: int, activation=None):
        """
        Initialize linear layer.
        
        Args:
            input_dim (int): Input dimension
            output_dim (int): Output dimension
            activation: Optional activation function
        """
        super(Linear, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Args:
            x (Tensor): Input tensor
            
        Returns:
            Tensor: Output tensor after linear transformation and optional activation
        """
        if self.activation is None:
            return self.linear(x)
        else:
            return self.activation(self.linear(x))
        

class MLPTimeScoreNet(nn.Module):
    """
    Time-conditioned MLP for density ratio estimation.
    
    This network models the "time score" s_t(x) = d/dt log r_t(x), where r_t(x)
    is the density ratio between two distributions along a flow. The time score
    is integrated to obtain log density ratios, which are used in the DRE objective.
    
    Architecture:
        - First layer: ConcatLinear (concatenates x and t)
        - Hidden layers: Standard Linear layers
        - Output layer: Linear layer outputting scalar score

    """
    
    def __init__(self, input_dim: int, time_dim: int, hidden_dims: list, layer_type: str, activation=None):
        """
        Initialize time score network.

        Args:
            input_dim (int): Input feature dimension (data dimension)
            time_dim (int): Time embedding dimension (typically 1)
            hidden_dims (list): List of hidden layer dimensions
            layer_type (str): Type of first layer ('concatlinear' for time conditioning)
            activation: Activation function for hidden layers
        
        Raises:
            ValueError: If layer_type is not supported
        """
        super(MLPTimeScoreNet, self).__init__()

        self.input_dim = input_dim
        self.time_dim = time_dim
        self.hidden_dims = hidden_dims
        self.layer_type = layer_type
        self.activation = activation

        # Validate layer type
        layer_cls = {"concatlinear": ConcatLinear,}.get(layer_type)
        if layer_cls is None:
            raise ValueError(f"Invalid layer type: {layer_type}. Choose 'linear' or 'squash'.")

        layers = nn.ModuleList()

        # First layer
        self.first_layer = layer_cls(input_dim, time_dim, hidden_dims[0], activation)

        # Hidden layers
        if len(hidden_dims) > 1:
            for in_dim, out_dim in zip(hidden_dims[:-1], hidden_dims[1:]):
                layers.append(Linear(in_dim, out_dim, activation))
        else:
            pass

        # Output layer: produce scalar time score (no activation)
        # Output dimension is 1 for time score: s_t(x) ∈ ℝ
        layers.append(Linear(hidden_dims[-1], 1, activation=None))

        self.layers = nn.Sequential(*layers)

    def forward(self, x, t):
        """
        Compute time score s_t(x) at given positions and time.
        
        The time score represents the instantaneous rate of change of the
        log density ratio: s_t(x) = d/dt log r_t(x).

        Args:
            x (Tensor): Input positions, shape (batch_size, input_dim)
            t (Tensor): Time values, shape (batch_size,) or (1,)

        Returns:
            Tensor: Time scores, shape (batch_size, 1)
        """
        t = t.view(-1, self.time_dim) # reshape to (batch_size, time_dim) if it is not in that shape
        t = t.expand(x.size(0),1) # if t has batch_size=1, expand it to the batch_size of x
        h = self.first_layer(x, t)

        return self.layers(h)

# ============================================================================
# Time Score Network Integration Utilities
# ============================================================================

def timescorenet_odeint(timescore_net, x, time, method, device):
    """
    Integrate time score network to compute log density ratio.
    
    Computes log r(x) = ∫_0^T s_t(x_t) dt by numerically integrating the time score
    along a fixed trajectory. This gives the total log density ratio from time 0 to T.
    
    Args:
        timescore_net (MLPTimeScoreNet): Time score network s_t(x)
        x (torch.Tensor): Trajectory point, shape (batch_size, data_dim)
        time (torch.Tensor): Time grid for integration, shape (num_timesteps,)
        method (str): Integration method ('rk4' or 'rk38')
        device: Device to run computation on
        
    Returns:
        torch.Tensor: Integrated log density ratio, shape (batch_size, 1)
    """
    x = x.to(device)
    sols = torch.zeros(time.shape[0], x.shape[0], 1).to(device) # (timesteps, batch_size, 1)

    for i in range(time.shape[0]-1):
        time_interval = torch.tensor([time[i], time[i+1]]).to(device)

        if method in ["rk38"]:
            sol = timescorenet_integration_rk38(timescore_net, x, time_interval)
            sols[i+1,:,:] = sols[i,:,:] + sol
        elif method in ["rk4"]:
            sol = timescorenet_integration_rk4(timescore_net, x, time_interval)
            sols[i+1,:,:] = sols[i,:,:] + sol
        else:
            raise ValueError("not a valid integration method")
    
    return sols[-1,:,:]


def timescorenet_interval_odeint(timescore_net, x_trajectory, timesteps, method, reverse, device):
    """
    Compute DRE training loss by integrating time score along trajectories.
    
    Args:
        timescore_net (MLPTimeScoreNet): Time score network s_t(x)
        x_trajectory (torch.Tensor): Trajectory samples, shape (num_timesteps, batch_size, data_dim)
        timesteps (torch.Tensor): Time values corresponding to trajectory, shape (num_timesteps,)
        method (str): Integration method ('rk4' or 'rk38')
        reverse (bool): If True, integrate backward in time
        device: Device to run computation on
        
    Returns:
        torch.Tensor: Scalar loss value
    """
    # Softplus for numerical stability in log-density ratio computation
    softplus = torch.nn.Softplus(beta=1)
    loss_sum = 0.

    for i in range(x_trajectory.shape[0]-1):
        time_interval = torch.tensor([timesteps[i], timesteps[i+1]]).to(device)

        if method in ["rk38"]:
            if reverse:
                logit = timescorenet_integration_rk38(timescore_net, x_trajectory[i+1,:,:], time_interval)
            else:
                logit = timescorenet_integration_rk38(timescore_net, x_trajectory[i,:,:], time_interval)
        elif method in ["rk4"]:
            if reverse:
                logit = timescorenet_integration_rk4(timescore_net, x_trajectory[i+1,:,:], time_interval)
            else:
                logit = timescorenet_integration_rk4(timescore_net, x_trajectory[i,:,:], time_interval)
        else:
            raise ValueError("not a valid integration method")

        loss_sum += softplus(logit).mean() # mean over batch and sum over timesteps

    return loss_sum


def timescorenet_integration_rk38(timescore_net, x, t):
    """
    3/8-rule 4th-order Runge-Kutta integration for time score.
    
    Implements the classical RK38 method to numerically integrate the time score
    over a single time interval [t[0], t[1]]. This method provides 4th-order
    accuracy and better stability than standard RK4 for some problems.
    
    The RK38 formula:
        ∫_{t0}^{t1} f(t) dt ≈ h/8 * (k1 + 3*k2 + 3*k3 + k4)
    where:
        k1 = f(t0)
        k2 = f(t0 + h/3)
        k3 = f(t0 + 2h/3)
        k4 = f(t0 + h)
    
    Args:
        timescore_net (MLPTimeScoreNet): Time score function s_t(x)
        x (torch.Tensor): Position to evaluate at, shape (batch_size, data_dim)
        t (torch.Tensor): Time interval [t_start, t_end], shape (2,)
    
    Returns:
        torch.Tensor: Integrated value over the interval, shape (batch_size, 1)
    """
    h = t[1] - t[0]  # Time step size
        
    # Evaluate time score at 4 intermediate points
    k1 = timescore_net(x, t[0])
    k2 = timescore_net(x, t[0] + h/3)
    k3 = timescore_net(x, t[0] + 2*h/3)
    k4 = timescore_net(x, t[0] + h)
    
    # Weighted combination for 3/8-rule
    sol = (h/8) * (k1 + 3*k2 + 3*k3 + k4)

    return sol


def timescorenet_integration_rk4(timescore_net, x, t):
    """
    Standard 4th-order Runge-Kutta integration for time score.
    
    Implements the classical RK4 method to numerically integrate the time score
    over a single time interval [t[0], t[1]]. This is the most widely used
    4th-order integration scheme.
    
    The RK4 formula:
        ∫_{t0}^{t1} f(t) dt ≈ h/6 * (k1 + 2*k2 + 2*k3 + k4)
    where:
        k1 = f(t0)
        k2 = f(t0 + h/2)
        k3 = f(t0 + h/2)
        k4 = f(t0 + h)
    
    Args:
        timescore_net (MLPTimeScoreNet): Time score function s_t(x)
        x (torch.Tensor): Position to evaluate at, shape (batch_size, data_dim)
        t (torch.Tensor): Time interval [t_start, t_end], shape (2,)
    
    Returns:
        torch.Tensor: Integrated value over the interval, shape (batch_size, 1)
    """
    h = t[1] - t[0]  # Time step size
        
    # Evaluate time score at 4 intermediate points
    k1 = timescore_net(x, t[0])
    k2 = timescore_net(x, t[0] + h/2)
    k3 = timescore_net(x, t[0] + h/2)
    k4 = timescore_net(x, t[0] + h)

    # Weighted combination for standard RK4
    sol = (h/6) * (k1 + 2*k2 + 2*k3 + k4)

    return sol
    
