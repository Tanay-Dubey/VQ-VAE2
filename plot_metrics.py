import argparse
import csv
import os

import matplotlib.pyplot as plt


def read_csv(path):
    rows = []
    with open(path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def col_float(rows, key):
    xs, ys = [], []
    for r in rows:
        val = r.get(key, '')
        if val != '':
            xs.append(int(r['epoch']))
            ys.append(float(val))
    return xs, ys


def plot_vqvae(csv_path, out_dir):
    if not os.path.exists(csv_path):
        print(f'Skipping {csv_path} (not found)')
        return
    rows = read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ex, ty = col_float(rows, 'train_mse')
    vx, vy = col_float(rows, 'val_mse')
    axes[0].plot(ex, ty, label='Train MSE', linewidth=2)
    if vx:
        axes[0].plot(vx, vy, label='Val MSE', linewidth=2)
        best_idx = min(range(len(vy)), key=lambda i: vy[i])
        axes[0].scatter([vx[best_idx]], [vy[best_idx]], color='red', zorder=5,
                        label=f'Best Val: {vy[best_idx]:.5f} (Ep {vx[best_idx]})')
    axes[0].set_title('VQ-VAE Reconstruction MSE')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    ex, ty = col_float(rows, 'train_latent')
    vx, vy = col_float(rows, 'val_latent')
    axes[1].plot(ex, ty, label='Train Latent Loss', linewidth=2)
    if vx:
        axes[1].plot(vx, vy, label='Val Latent Loss', linewidth=2)
    axes[1].set_title('VQ-VAE Commitment Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Latent Loss')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(out_dir, 'vqvae_training_plot.png')
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'Saved {out_path}')


def plot_prior(csv_path, title_prefix, out_name, out_dir):
    if not os.path.exists(csv_path):
        print(f'Skipping {csv_path} (not found)')
        return
    rows = read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ex, ty = col_float(rows, 'train_nll')
    vx, vy = col_float(rows, 'val_nll')
    axes[0].plot(ex, ty, label='Train NLL', linewidth=2)
    if vx:
        axes[0].plot(vx, vy, label='Val NLL', linewidth=2)
        best_idx = min(range(len(vy)), key=lambda i: vy[i])
        axes[0].axvline(vx[best_idx], color='red', linestyle='--', alpha=0.6)
        axes[0].scatter([vx[best_idx]], [vy[best_idx]], color='red', zorder=5,
                        label=f'Best Val: {vy[best_idx]:.4f} (Ep {vx[best_idx]})')
    axes[0].set_title(f'{title_prefix} Negative Log-Likelihood (NLL)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('NLL (nats)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    ex, ty = col_float(rows, 'train_acc')
    vx, vy = col_float(rows, 'val_acc')
    axes[1].plot(ex, [y * 100 for y in ty], label='Train Token Acc (%)', linewidth=2)
    if vx:
        axes[1].plot(vx, [y * 100 for y in vy], label='Val Token Acc (%)', linewidth=2)
    axes[1].set_title(f'{title_prefix} Codebook Token Accuracy (512-way)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(out_dir, out_name)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'Saved {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_dir', type=str, default='checkpoint')
    parser.add_argument('--out_dir', type=str, default='plots')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    plot_vqvae(os.path.join(args.ckpt_dir, 'vqvae_metrics.csv'), args.out_dir)
    plot_prior(
        os.path.join(args.ckpt_dir, 'pixelsnail_top_metrics.csv'),
        'Top Prior (32x32)',
        'pixelsnail_top_plot.png',
        args.out_dir,
    )
    plot_prior(
        os.path.join(args.ckpt_dir, 'pixelsnail_bottom_metrics.csv'),
        'Bottom Prior (64x64)',
        'pixelsnail_bottom_plot.png',
        args.out_dir,
    )
