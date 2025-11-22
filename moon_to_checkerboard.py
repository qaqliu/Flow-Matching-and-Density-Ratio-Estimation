from src import get_data, training, model, visualize
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch
from argparse import Namespace
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import argparse
import yaml
import wandb
import transformers
import time
import matplotlib.colors as mcolors
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# Configuration Loading
# ============================================================================
parser = argparse.ArgumentParser(description='Load hyperparameters from a YAML file.')
parser.add_argument('--config', default = 'configs/moon_to_checkerboard.yaml', type=str, help='Path to the YAML file')
args_parsed = parser.parse_args()

with open(args_parsed.config, 'r') as file:
    config = yaml.safe_load(file)

data_dim = config['data']['dim']

os.makedirs('results', exist_ok=True)
os.makedirs('chkpts', exist_ok=True)

if __name__ == "__main__":
    # ========================================================================
    # Data Generation
    # ========================================================================
    
    # Generate source distribution: Two Moons dataset
    # This creates a classic crescent-shaped 2D distribution
    p_tensor = get_data.gen_moons(
        num_samples=config['data']['n_samples'], 
        random_seed=config['data']['random_seed']
    )
    q_tensor = get_data.inf_train_gen(
        img_path='img_checkerboard.png', 
        data_size=config['data']['n_samples'],
        random_seed=config['data']['random_seed']
    )
    
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    axs[0].scatter(p_tensor[:, 0], p_tensor[:, 1], s=1)
    axs[0].set_title('Source Distribution (Moons)')
    axs[0].set_xlim(-4.2, 4.2)
    axs[0].set_ylim(-4.2, 4.2)
    axs[1].scatter(q_tensor[:, 0], q_tensor[:, 1], s=1)
    axs[1].set_title('Target Distribution (Checkerboard)')
    axs[1].set_xlim(-4.2, 4.2)
    axs[1].set_ylim(-4.2, 4.2)

    plt.savefig('results/moon_to_checkerboard_data.png', dpi=300)
    plt.close()
    
    # ========================================================================
    # Flow Matching Model Training
    # ========================================================================
    
    # Extract Flow Matching hyperparameters from config
    fm_path = config['fm_training']['save_path']
    fm_hidden = config['fm_model']['hidden']
    h_k = config['fm_model']['h_k']
    h_steps = config['fm_model']['h_steps']
    num_int_pts = config['fm_model']['num_int_pts']
    fm_activation = config['fm_model']['activation']
    fm_batch_size = config['fm_training']['batch_size']
    fm_lr = config['fm_training']['lr']
    fm_epochs = config['fm_training']['epochs']
    fm_log_freq = config['fm_training']['log_freq']
    fm_wandb_project = config['fm_training']['wandb']['project']
    fm_wandb_name = config['fm_training']['wandb']['name']
    
    # Check if pre-trained model exists
    if not os.path.exists(fm_path):
        print("Starting Flow Matching training...")
        
        # Initialize ODE function network (vector field parameterization)
        odefunc = model.ODEFunc(
            data_dim=data_dim,
            layer_config=fm_hidden,
            activation=fm_activation,
            use_time=True,
        ).to(device)
        
        # Wrap ODE function in Flow Matching model
        flow = model.Flow_Matching(
            odefunc=odefunc,
            h_k=h_k,
        ).to(device)
        print("flow model structure:")
        print(flow)
        
        sdict = {
            'hidden': fm_hidden,
            'h_k': h_k,
            'batch_size': fm_batch_size,
            'lr': fm_lr,
            'epochs': fm_epochs,
        }
        run = wandb.init(project=fm_wandb_project, name=fm_wandb_name, config=sdict)
        training.train_FM_OT(
            flow=flow,
            p_tensor=p_tensor,
            q_tensor=q_tensor,
            num_epochs=fm_epochs,
            lr=fm_lr,
            batch_size=fm_batch_size,
            save_path=fm_path,
            device=device,
            log_freq=fm_log_freq,
        )
        
        run.finish()
        print(f"Flow Matching model trained and saved to {fm_path}.")
    else:
        # Load pre-trained model if it exists
        print(f"Flow Matching model loaded from {fm_path}.")
        checkpoint = torch.load(fm_path, weights_only=False)
        flow = checkpoint['model']
        
    # ========================================================================
    # Trajectory Generation
    # ========================================================================
    
    # Extract ODE solver parameters
    ode_solver = config['traj']['ode_solver']  # Solver method (e.g., 'dopri5', 'rk4')
    rtol = config['traj']['rtol']  # Relative tolerance for ODE integration
    atol = config['traj']['atol']  # Absolute tolerance for ODE integration
    
    print("Generating trajectory using the trained Flow Matching model...")
    
    p_tensor = p_tensor.to(device)
    q_tensor = q_tensor.to(device)
    
    with torch.no_grad():
        traj = flow.push_forward(
            x0=p_tensor,
            h_steps=h_steps,
            ode_solver=ode_solver,
            rtol=rtol,
            atol=atol,
            num_int_pts=num_int_pts,
            reverse=False,
            full_traj=True,
        )
        traj_reverse = flow.push_forward(
            x0=q_tensor,
            h_steps=h_steps,
            ode_solver=ode_solver,
            rtol=rtol,
            atol=atol,
            num_int_pts=num_int_pts,
            reverse=True,
            full_traj=True,
        )
    
    # Visualize both forward and reverse trajectories
    visualize.visualize_trajactory(
        traj,
        traj_reverse,
        save_path_png='results/moon_to_checkerboard_trajectory.png',
    )
    
    # Ensure exact matching at final time (correct for numerical errors)
    traj[-1, :, :] = q_tensor

    # ========================================================================
    # Density Ratio Estimation (DRE) Training
    # ========================================================================
    
    # Extract DRE hyperparameters from config
    dre_path = config['dre_training']['save_path']
    dre_activation_str = config['dre_model']['activation']
    dre_activation = {'relu': torch.nn.ReLU(),
                      'softplus': torch.nn.Softplus(beta=20),
                      'tanh': torch.nn.Tanh(),
                     }[dre_activation_str]
    dre_hidden = config['dre_model']['hidden']
    
    dre_lr = config['dre_training']['lr']
    dre_batch_size = config['dre_training']['batch_size']
    dre_epochs = config['dre_training']['epochs']
    dre_weight_decay = config['dre_training']['weight_decay']
    dre_log_freq = config['dre_training']['log_freq']
    dre_int_method = config['dre_training']['int_method']
    dre_wandb_project = config['dre_training']['wandb']['project']
    dre_wandb_name = config['dre_training']['wandb']['name']
    dre_cosine_warmup = config['dre_training']['cosine_warmup']
    
    # Check if pre-trained DRE model exists
    if not os.path.exists(dre_path):
        dre = model.MLPTimeScoreNet(
            input_dim=data_dim,
            time_dim=1,
            hidden_dims=dre_hidden,
            layer_type='concatlinear',
            activation=dre_activation,
        ).to(device)
        
        print("DRE model structure:")
        print(dre)
        
        # Create time grid for integration along trajectories
        num_timesteps = h_steps
        timesteps = torch.linspace(0, 1, num_timesteps + 1)  # Forward time: 0 → 1
        timesteps_reversed = torch.linspace(1, 0, num_timesteps + 1)  # Reverse time: 1 → 0
        
        print(f"Starting DRE training...")
        print(f'DRE time grid: {timesteps}')
        
        optimizer = torch.optim.Adam(dre.parameters(), lr=dre_lr, weight_decay=dre_weight_decay)
        
        # Optional: learning rate scheduler with cosine annealing and warmup
        if dre_cosine_warmup > 0:
            scheduler = transformers.get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=dre_cosine_warmup,
                num_training_steps=dre_epochs,
            )
        
        dre.train()
        sdict = {
            'hidden': dre_hidden,
            'activation': dre_activation_str,
            'lr': dre_lr,
            'batch_size': dre_batch_size,
            'epochs': dre_epochs,
            'weight_decay': dre_weight_decay,
        }
        run = wandb.init(project=dre_wandb_project, name=dre_wandb_name, config=sdict)
        start_time = time.time()
        for epoch in range(dre_epochs):
            # Sample a batch from the trajectory
            # Randomly permute samples to create diverse batches
            train_batch = traj[:, torch.randperm(traj.shape[1])[:dre_batch_size], :].to(device)
            
            # Perform one DRE training update
            loss = training.dre_update(
                dre=dre,
                traj_batch=train_batch,
                timesteps=timesteps,
                timesteps_reversed=timesteps_reversed,
                int_method=dre_int_method,
                device=device,
                optimizer=optimizer,
                scheduler=scheduler if dre_cosine_warmup > 0 else None,
            )
            if (epoch + 1) % dre_log_freq == 0:
                elapsed = time.time() - start_time
                print(f"Epoch {epoch+1}/{dre_epochs}, DRE Loss: {loss:.5f}, Time: {elapsed:.2f}s")
                start_time = time.time()
            wandb.log({"dre_loss": loss, "epoch": epoch})
        
        run.finish()
        
        # Save trained DRE model
        sdict = {
            "model": dre,
            "optimizer": optimizer.state_dict(),
        }
        torch.save(sdict, dre_path)
        print(f"DRE model trained and saved to {dre_path}.")
    
    else:
        # Load pre-trained DRE model if it exists
        print(f"DRE model loaded from {dre_path}.")
        checkpoint = torch.load(dre_path, weights_only=False)
        dre = checkpoint['model']
        
    # ========================================================================
    # DRE Evaluation and Visualization
    # ========================================================================
    
    # Set model to evaluation mode
    dre.eval()
    test = torch.cat([p_tensor, q_tensor], dim=0).to(device)
    num_timesteps = h_steps
    timesteps = torch.linspace(0, 1, num_timesteps + 1)
    with torch.no_grad():
        dre_estimate = model.timescorenet_odeint(
            dre,
            test,
            timesteps,
            dre_int_method,
            device,
        )

    # Visualize density ratio estimates as a heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    norm = mcolors.TwoSlopeNorm(vmin=-5, vcenter=0.0, vmax=5)
    sc = ax.scatter(test[:, 0].cpu(), test[:, 1].cpu(), s=1, 
                   c=dre_estimate.cpu().numpy(), cmap='coolwarm', norm=norm)
    plt.colorbar(sc, label='DRE Estimate')
    plt.savefig('results/moon_to_checkerboard_dre.png', dpi=300)
    plt.close()