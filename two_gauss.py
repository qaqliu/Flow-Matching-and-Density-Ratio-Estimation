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
parser.add_argument('--config', default = 'configs/two_gauss.yaml', type=str, help='Path to the YAML file')
args_parsed = parser.parse_args()

with open(args_parsed.config, 'r') as file:
    config = yaml.safe_load(file)

data_dim = 2

os.makedirs('results', exist_ok=True)
os.makedirs('chkpts', exist_ok=True)

if __name__ == "__main__":
    centers_and_stds_p = config['data']['centers_and_stds_p']
    rhos_p = config['data']['rhos_p']
    centers_and_stds_q = config['data']['centers_and_stds_q']
    rhos_q = config['data']['rhos_q']
    test_size = config['data']['test_size']
    dataset = get_data.TwoGauss(
        centers_and_stds_p=centers_and_stds_p,
        rhos_p=rhos_p,
        centers_and_stds_q=centers_and_stds_q,
        rhos_q=rhos_q,
    )
    
    test_p, test_q = dataset.sample(test_size)
    fig, ax = plt.subplots(figsize=(6,6))
    ax.scatter(test_p[:, 0], test_p[:, 1], s=1, color='blue', label='Distribution p')
    ax.scatter(test_q[:, 0], test_q[:, 1], s=1, color='red', label='Distribution q')
    ax.set_title('Two Gaussian Mixture Distributions')
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, 4.5)
    plt.savefig('results/two_gauss_distributions.png', dpi=300)
    plt.close()
    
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
    
    if not os.path.exists(fm_path):
        print("Starting Flow Matching training...")
        
        odefunc = model.ODEFunc(
            data_dim=data_dim,
            layer_config=fm_hidden,
            activation=fm_activation,
            use_time=True,
        ).to(device)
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
        run = wandb.init(
            project=fm_wandb_project,
            name=fm_wandb_name,
            config=sdict,
        )
        training.train_FM_OT_infinite(
            flow=flow,
            dataset=dataset,
            epochs=fm_epochs,
            lr=fm_lr,
            batch_size=fm_batch_size,
            path=fm_path,
            device=device,
            log_freq=fm_log_freq,
        )
        run.finish()
        
    else:
        print(f"Flow Matching model already exists at {fm_path}, skipping training.")
    # Load trained Flow Matching model
        checkpoint = torch.load(fm_path, weights_only=False)
        flow = checkpoint['model']
        flow.to(device)
        
    flow.eval()
    
    ode_solver = config['traj']['ode_solver']  # Solver method (e.g., 'dopri5', 'rk4')
    rtol = config['traj']['rtol']  # Relative tolerance for ODE integration
    atol = config['traj']['atol']
    with torch.no_grad():
        test_p = test_p.to(device)
        test_q = test_q.to(device)
        
        traj = flow.push_forward(
            x0=test_p,
            h_steps=h_steps,
            ode_solver=ode_solver,
            rtol=rtol,
            atol=atol,
            num_int_pts=num_int_pts,
            reverse=False,
            full_traj=True,
        )
        traj_reverse = flow.push_forward(
            x0=test_q,
            h_steps=h_steps,
            ode_solver=ode_solver,
            rtol=rtol,
            atol=atol,
            num_int_pts=num_int_pts,
            reverse=True,
            full_traj=True,
        )
        
        visualize.visualize_trajactory(
            traj=traj,
            traj_reverse=traj_reverse,
            save_path_png='results/two_gauss_trajectories.png',
            xlim=(-4.5, 4.5),
            ylim=(-4.5, 4.5),
        )
        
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
    dre_eval_freq = config['dre_training']['eval_freq']
    dre_int_method = config['dre_training']['int_method']
    dre_wandb_project = config['dre_training']['wandb']['project']
    dre_wandb_name = config['dre_training']['wandb']['name']
    dre_cosine_warmup = config['dre_training']['cosine_warmup']
    num_timesteps = h_steps
    timesteps = torch.linspace(0, 1, num_timesteps + 1)  # Forward time: 0 → 1
    timesteps_reversed = torch.linspace(1, 0, num_timesteps + 1)  # Reverse time: 1 → 0
    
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
        
        print(f"Starting DRE training...")
        print(f'DRE time grid: {timesteps}')
        
        optimizer = torch.optim.Adam(dre.parameters(), lr=dre_lr, weight_decay=dre_weight_decay)
        
        if dre_cosine_warmup > 0:
            scheduler = transformers.get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=dre_cosine_warmup,
                num_training_steps=dre_epochs,
            )
            
        dre.train()
        flow.eval()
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
            p_batch, q_batch = dataset.sample(dre_batch_size)
            with torch.no_grad():
                p_batch = p_batch.to(device)
                q_batch = q_batch.to(device)
                traj_batch = flow.push_forward(
                    x0=p_batch,
                    h_steps=h_steps,
                    ode_solver=ode_solver,
                    rtol=rtol,
                    atol=atol,
                    num_int_pts=num_int_pts,
                    reverse=False,
                    full_traj=True,
                )
                traj_batch[-1, :, :] = q_batch  # Ensure endpoint is exactly q_batch
            loss = training.dre_update(
                dre=dre,
                traj_batch=traj_batch,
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
            if (epoch + 1) % dre_eval_freq == 0:
                test_p, test_q = dataset.sample(test_size)
                test = torch.cat([test_p, test_q], dim=0).to(device)
                with torch.no_grad():
                    dre.eval()
                    dre_density_ratio = model.timescorenet_odeint(
                        dre,
                        test,
                        timesteps,
                        dre_int_method,
                        device
                    ).view(-1)
                    true_p_density = dataset.density_p(test)
                    true_q_density = dataset.density_q(test)
                    true_density_ratio = (true_q_density / true_p_density) + 1e-10
                    true_density_ratio = torch.log(true_density_ratio).view(-1)
                    dre_error = torch.abs(dre_density_ratio - true_density_ratio)
                    print(f"    DRE Evaluation Error (MAE): {dre_error.mean().item():.5f}")
            wandb.log({"dre_loss": loss, "epoch": epoch})
        sdict = {
            "model": dre,
            "optimizer": optimizer.state_dict(),
        }
        torch.save(sdict, dre_path)
        print(f"DRE model saved to {dre_path}")
        run.finish()
    else:
        print(f"DRE model already exists at {dre_path}, skipping training.")
        # Load trained DRE model
        checkpoint = torch.load(dre_path, weights_only=False)
        dre = checkpoint['model']
        
    dre.eval()
    test_p, test_q = dataset.sample(test_size)
    test = torch.cat([test_p, test_q], dim=0).to(device)
    with torch.no_grad():
        dre_density_ratio = model.timescorenet_odeint(
            dre,
            test,
            timesteps,
            dre_int_method,
            device
        ).view(-1)
        true_p_density = dataset.density_p(test)
        true_q_density = dataset.density_q(test)
        true_density_ratio = (true_q_density / true_p_density) + 1e-10
        true_density_ratio = torch.log(true_density_ratio).view(-1)
        dre_error = torch.abs(dre_density_ratio - true_density_ratio)
        dre_log_error = torch.log(torch.abs(dre_density_ratio - true_density_ratio)+1e-10)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].hist(
        dre_density_ratio.cpu().numpy(),
        bins=50,
        color='red',
        alpha=0.4,
        label='DRE Estimated Log Density Ratio',
        density=True,
    )
    axs[0].hist(
        true_density_ratio.cpu().numpy(),
        bins=50,
        color='gray',
        alpha=0.4,
        label='True Log Density Ratio',
        density=True,
    )
    axs[0].set_title(f'MAE: {dre_error.mean().item():.5f}')
    axs[0].legend()
    axs[1].hist(
        dre_log_error.cpu().numpy(),
        bins=50,
        color='red',
        alpha=0.7,
    )
    axs[1].set_title('Log Absolute Error Histogram')
    plt.savefig('results/two_gauss_dre_results.png', dpi=300)
    plt.close()