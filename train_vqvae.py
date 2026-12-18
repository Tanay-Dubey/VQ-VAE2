import argparse
import csv
import glob
import os
import re
import sys
import time

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
from tqdm import tqdm

from vqvae import VQVAE
from scheduler import CycleScheduler
import distributed as dist


def train(epoch, loader, model, optimizer, scheduler, device):
    if dist.is_primary():
        loader = tqdm(loader)

    criterion = nn.MSELoss()

    latent_loss_weight = 0.25
    sample_size = 25

    mse_sum = 0.0
    latent_sum = 0.0
    mse_n = 0

    for i, (img, label) in enumerate(loader):
        model.zero_grad()

        img = img.to(device)

        out, latent_loss = model(img)
        recon_loss = criterion(out, img)
        latent_loss = latent_loss.mean()
        loss = recon_loss + latent_loss_weight * latent_loss
        loss.backward()

        if scheduler is not None:
            scheduler.step()
        optimizer.step()

        part_mse_sum = recon_loss.item() * img.shape[0]
        part_latent_sum = latent_loss.item() * img.shape[0]
        part_mse_n = img.shape[0]
        comm = {
            "mse_sum": part_mse_sum,
            "latent_sum": part_latent_sum,
            "mse_n": part_mse_n,
        }
        comm = dist.all_gather(comm)

        for part in comm:
            mse_sum += part["mse_sum"]
            latent_sum += part["latent_sum"]
            mse_n += part["mse_n"]

        if dist.is_primary():
            lr = optimizer.param_groups[0]["lr"]

            loader.set_description(
                (
                    f"epoch: {epoch + 1}; mse: {recon_loss.item():.5f}; "
                    f"latent: {latent_loss.item():.3f}; avg mse: {mse_sum / mse_n:.5f}; "
                    f"lr: {lr:.5f}"
                )
            )

            if i % 100 == 0:
                model.eval()

                sample = img[:sample_size]

                with torch.no_grad():
                    out, _ = model(sample)

                try:
                    utils.save_image(
                        torch.cat([sample, out], 0),
                        f"sample/{str(epoch + 1).zfill(5)}_{str(i).zfill(5)}.png",
                        nrow=sample_size,
                        normalize=True,
                        value_range=(-1, 1),
                    )
                except OSError as e:
                    print(f"Warning: could not save sample image ({e})")

                model.train()

    return mse_sum / mse_n, latent_sum / mse_n


@torch.no_grad()
def evaluate(loader, model, device):
    model.eval()
    criterion = nn.MSELoss()

    mse_sum = 0.0
    latent_sum = 0.0
    mse_n = 0

    for img, _ in loader:
        img = img.to(device)
        out, latent_loss = model(img)
        recon_loss = criterion(out, img)
        latent_loss = latent_loss.mean()

        comm = {
            "mse_sum": recon_loss.item() * img.shape[0],
            "latent_sum": latent_loss.item() * img.shape[0],
            "mse_n": img.shape[0],
        }
        comm = dist.all_gather(comm)
        for part in comm:
            mse_sum += part["mse_sum"]
            latent_sum += part["latent_sum"]
            mse_n += part["mse_n"]

    model.train()
    return mse_sum / mse_n, latent_sum / mse_n


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if dist.is_primary():
        os.makedirs(args.ckpt_dir, exist_ok=True)
        os.makedirs("sample", exist_ok=True)

    args.distributed = dist.get_world_size() > 1

    transform = transforms.Compose(
        [
            transforms.Resize(args.size),
            transforms.CenterCrop(args.size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    dataset = datasets.ImageFolder(args.path, transform=transform)
    sampler = dist.data_sampler(dataset, shuffle=True, distributed=args.distributed)
    loader = DataLoader(
        dataset, batch_size=args.batch // max(args.n_gpu, 1), sampler=sampler, num_workers=2
    )

    val_loader = None
    if args.val_path is not None:
        val_dataset = datasets.ImageFolder(args.val_path, transform=transform)
        val_sampler = dist.data_sampler(
            val_dataset, shuffle=False, distributed=args.distributed
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch // max(args.n_gpu, 1),
            sampler=val_sampler,
            num_workers=2,
        )

    model = VQVAE().to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = None
    if args.sched == "cycle":
        scheduler = CycleScheduler(
            optimizer,
            args.lr,
            n_iter=len(loader) * args.epoch,
            momentum=None,
            warmup_proportion=0.05,
        )

    start_epoch = 0
    best_score = float("inf")

    ckpt_path = args.ckpt
    if args.resume and ckpt_path is None:
        default_last = os.path.join(args.ckpt_dir, "vqvae_last.pt")
        if os.path.exists(default_last):
            ckpt_path = default_last
        else:
            numbered = []
            for p in glob.glob(os.path.join(args.ckpt_dir, "vqvae_*.pt")):
                m = re.search(r"vqvae_(\d+)\.pt$", p)
                if m:
                    numbered.append((int(m.group(1)), p))
            if numbered:
                numbered.sort()
                ckpt_path = numbered[-1][1]

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if scheduler is not None and ckpt.get("scheduler") is not None:
                scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt.get("epoch", 0)
            best_score = ckpt.get("best_score", float("inf"))
        else:
            model.load_state_dict(ckpt)
            if args.resume:
                m = re.search(r"vqvae_(\d+)\.pt$", ckpt_path)
                if m:
                    start_epoch = int(m.group(1))
                    if scheduler is not None:
                        for _ in range(start_epoch * len(loader)):
                            scheduler.step()
        if dist.is_primary():
            print(f"Resumed VQ-VAE from {ckpt_path} at epoch {start_epoch}")

    if args.distributed:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[dist.get_local_rank()],
            output_device=dist.get_local_rank(),
        )

    metrics_path = os.path.join(args.ckpt_dir, "vqvae_metrics.csv")
    if dist.is_primary() and not os.path.exists(metrics_path):
        with open(metrics_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["epoch", "train_mse", "train_latent", "val_mse", "val_latent", "lr"]
            )

    for i in range(start_epoch, args.epoch):
        if args.distributed:
            sampler.set_epoch(i)
        train_mse, train_latent = train(i, loader, model, optimizer, scheduler, device)
        val_mse, val_latent = (
            evaluate(val_loader, model, device)
            if val_loader is not None
            else (None, None)
        )

        if dist.is_primary():
            lr = optimizer.param_groups[0]["lr"]
            val_str = f"; val mse: {val_mse:.5f}" if val_mse is not None else ""
            print(
                f"[Epoch {i + 1}/{args.epoch}] train mse: {train_mse:.5f}; "
                f"train latent: {train_latent:.4f}{val_str}"
            )

            with open(metrics_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        i + 1,
                        f"{train_mse:.6f}",
                        f"{train_latent:.6f}",
                        f"{val_mse:.6f}" if val_mse is not None else "",
                        f"{val_latent:.6f}" if val_latent is not None else "",
                        f"{lr:.6f}",
                    ]
                )

            raw_model = model.module if args.distributed else model

            log_path = os.path.join(args.ckpt_dir, "vqvae_save_errors.log")
            score = val_mse if val_mse is not None else train_mse
            if score < best_score:
                if safe_torch_save(
                    raw_model.state_dict(),
                    os.path.join(args.ckpt_dir, "vqvae_best.pt"),
                    epoch=i + 1,
                    log_path=log_path,
                ):
                    best_score = score

            safe_torch_save(
                {
                    "epoch": i + 1,
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "best_score": best_score,
                },
                os.path.join(args.ckpt_dir, "vqvae_last.pt"),
                epoch=i + 1,
                log_path=log_path,
            )


def safe_torch_save(obj, path, epoch=None, log_path=None, retries=3):
    tmp_path = f"{path}.tmp"
    last_err = None
    for attempt in range(retries):
        try:
            torch.save(obj, tmp_path)
            if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 1024:
                raise OSError(f"Saved file {tmp_path} is empty or truncated")
            os.replace(tmp_path, path)
            return True
        except OSError as e:
            last_err = e
            print(f"Warning: save to {path} failed ({e}), retrying...")
            time.sleep(1)

    if os.path.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    msg = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] epoch={epoch} path={path} error={last_err}"
    print(f"ERROR: {msg}")
    targets = [log_path] if log_path else []
    targets.append(os.path.join("/tmp", "vqvae_save_errors.log"))
    for target in targets:
        try:
            with open(target, "a") as f:
                f.write(msg + "\n")
            break
        except OSError:
            continue
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_gpu", type=int, default=1)

    port = (
        2 ** 15
        + 2 ** 14
        + hash(os.getuid() if sys.platform != "win32" else 1) % 2 ** 14
    )
    parser.add_argument("--dist_url", default=f"tcp://127.0.0.1:{port}")

    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--epoch", type=int, default=560)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sched", type=str)
    parser.add_argument("--val_path", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--ckpt_dir", type=str, default="checkpoint")
    parser.add_argument("path", type=str)

    args = parser.parse_args()

    print(args)

    dist.launch(main, args.n_gpu, 1, 0, args.dist_url, args=(args,))
