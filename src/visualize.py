import matplotlib.pyplot as plt
import torch

def visualize_trajactory(
    traj,
    traj_reverse,
    save_path_png,
    xlim=(-4.2, 4.2),
    ylim=(-4.2, 4.2),
):
    xmin, xmax = xlim
    ymin, ymax = ylim
    num_steps = traj.shape[0]
    fig, axs = plt.subplots(2, num_steps, figsize=(num_steps * 2, 4))
    for i in range(num_steps):
        axs[0, i].scatter(traj[i, :, 0].cpu(), traj[i, :, 1].cpu(), s=0.05)
        axs[0, i].set_xlim(xmin, xmax)
        axs[0, i].set_ylim(ymin, ymax)
        axs[1, i].scatter(traj_reverse[i, :, 0].cpu(), traj_reverse[i, :, 1].cpu(), s=0.05)
        axs[1, i].set_xlim(xmin, xmax)
        axs[1, i].set_ylim(ymin, ymax)
    plt.savefig(save_path_png, dpi=300)
    plt.close()