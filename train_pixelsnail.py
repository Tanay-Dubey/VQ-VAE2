import argparse
import csv
import glob
import math
import os
import re
import time

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from apex import amp

except ImportError:
    amp = None

from dataset import LMDBDataset
from pixelsnail import PixelSNAIL
from scheduler import CycleScheduler


def train(args, epoch, loader, model, optimizer, scheduler, device, scaler=None):
    loader = tqdm(loader)

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    grad_accum = max(getattr(args, 'grad_accum', 1), 1)
    use_fp16 = getattr(args, 'fp16', False) and device == 'cuda'

    optimizer.zero_grad()

    for i, (top, bottom, label, _) in enumerate(loader):
        top = top.to(device)
        cond_label = label.to(device) if args.n_cond_class > 0 else None

        with torch.amp.autocast('cuda', enabled=use_fp16):
            if args.hier == 'top':
                target = top
                out, _ = model(top, label=cond_label)

            elif args.hier == 'bottom':
                bottom = bottom.to(device)
                target = bottom
                out, _ = model(bottom, condition=top, label=cond_label)

            loss = criterion(out, target)
            scaled_loss = loss / grad_accum

        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        if (i + 1) % grad_accum == 0 or (i + 1) == len(loader):
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

        _, pred = out.max(1)
        correct = (pred == target).sum().item()
        tokens = target.numel()

        total_loss += loss.item() * tokens
        total_correct += correct
        total_tokens += tokens

        lr = optimizer.param_groups[0]['lr']

        loader.set_description(
            (
                f'epoch: {epoch + 1}; nll: {loss.item():.5f}; '
                f'acc: {correct / tokens:.5f}; lr: {lr:.5f}'
            )
        )

    avg_nll = total_loss / total_tokens
    avg_bpd = avg_nll / math.log(2)
    avg_acc = total_correct / total_tokens
    return avg_nll, avg_bpd, avg_acc


@torch.no_grad()
def evaluate(args, loader, model, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    use_fp16 = getattr(args, 'fp16', False) and device == 'cuda'

    for top, bottom, label, _ in loader:
        top = top.to(device)
        cond_label = label.to(device) if args.n_cond_class > 0 else None

        with torch.amp.autocast('cuda', enabled=use_fp16):
            if args.hier == 'top':
                target = top
                out, _ = model(top, label=cond_label)

            elif args.hier == 'bottom':
                bottom = bottom.to(device)
                target = bottom
                out, _ = model(bottom, condition=top, label=cond_label)

            loss = criterion(out, target)
        _, pred = out.max(1)
        tokens = target.numel()

        total_loss += loss.item() * tokens
        total_correct += (pred == target).sum().item()
        total_tokens += tokens

    model.train()
    avg_nll = total_loss / total_tokens
    avg_bpd = avg_nll / math.log(2)
    avg_acc = total_correct / total_tokens
    return avg_nll, avg_bpd, avg_acc


def safe_torch_save(obj, path, epoch=None, log_path=None, retries=3):
    tmp_path = f'{path}.tmp'
    last_err = None
    for attempt in range(retries):
        try:
            torch.save(obj, tmp_path)
            if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 1024:
                raise OSError(f'Saved file {tmp_path} is empty or truncated')
            os.replace(tmp_path, path)
            return True
        except OSError as e:
            last_err = e
            print(f'Warning: save to {path} failed ({e}), retrying...')
            time.sleep(1)

    if os.path.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    msg = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] epoch={epoch} path={path} error={last_err}"
    print(f'ERROR: {msg}')
    targets = [log_path] if log_path else []
    targets.append(os.path.join('/tmp', 'pixelsnail_save_errors.log'))
    for target in targets:
        try:
            with open(target, 'a') as f:
                f.write(msg + '\n')
            break
        except OSError:
            continue
    return False


class PixelTransform:
    def __init__(self):
        pass

    def __call__(self, input):
        ar = np.array(input)

        return torch.from_numpy(ar).long()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--epoch', type=int, default=420)
    parser.add_argument('--hier', type=str, default='top')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--channel', type=int, default=256)
    parser.add_argument('--n_res_block', type=int, default=4)
    parser.add_argument('--n_res_channel', type=int, default=256)
    parser.add_argument('--n_out_res_block', type=int, default=0)
    parser.add_argument('--n_cond_res_block', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--amp', type=str, default='O0')
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--grad_accum', type=int, default=1)
    parser.add_argument('--sched', type=str)
    parser.add_argument('--ckpt', type=str)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--cond', action='store_true')
    parser.add_argument('--n_cond_class', type=int, default=0)
    parser.add_argument('--val_path', type=str, default=None)
    parser.add_argument('--ckpt_dir', type=str, default='checkpoint')
    parser.add_argument('path', type=str)

    args = parser.parse_args()

    print(args)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    dataset = LMDBDataset(args.path)
    loader = DataLoader(
        dataset, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True
    )

    val_loader = None
    if args.val_path is not None:
        val_dataset = LMDBDataset(args.val_path)
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch, shuffle=False, num_workers=4
        )

    ckpt = {}
    ckpt_path = args.ckpt
    if args.resume and ckpt_path is None:
        default_last = os.path.join(args.ckpt_dir, f'pixelsnail_{args.hier}_last.pt')
        if os.path.exists(default_last):
            ckpt_path = default_last
        else:
            numbered = []
            for p in glob.glob(
                os.path.join(args.ckpt_dir, f'pixelsnail_{args.hier}_*.pt')
            ):
                m = re.search(rf'pixelsnail_{re.escape(args.hier)}_(\d+)\.pt$', p)
                if m:
                    numbered.append((int(m.group(1)), p))
            if numbered:
                numbered.sort()
                ckpt_path = numbered[-1][1]

    cli_epoch = args.epoch
    cli_val_path = args.val_path

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device)
        if 'args' in ckpt:
            args = ckpt['args']
            args.epoch = max(getattr(args, 'epoch', cli_epoch), cli_epoch)
            if cli_val_path is not None:
                args.val_path = cli_val_path
        if not hasattr(args, 'n_cond_class'):
            args.n_cond_class = 0
    elif args.cond and args.n_cond_class == 0:
        if dataset.num_classes <= 0:
            raise ValueError(
                'num_classes not found in LMDB; re-run extract_code.py or pass --n_cond_class'
            )
        args.n_cond_class = dataset.num_classes

    if args.hier == 'top':
        model = PixelSNAIL(
            [32, 32],
            512,
            args.channel,
            5,
            4,
            args.n_res_block,
            args.n_res_channel,
            dropout=args.dropout,
            n_out_res_block=args.n_out_res_block,
            n_cond_class=args.n_cond_class,
        )

    elif args.hier == 'bottom':
        model = PixelSNAIL(
            [64, 64],
            512,
            args.channel,
            5,
            4,
            args.n_res_block,
            args.n_res_channel,
            attention=False,
            dropout=args.dropout,
            n_cond_res_block=args.n_cond_res_block,
            cond_res_channel=args.n_res_channel,
            n_cond_class=args.n_cond_class,
        )

    if 'model' in ckpt:
        model.load_state_dict(ckpt['model'])

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    if 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])

    if amp is not None and device == 'cuda':
        model, optimizer = amp.initialize(model, optimizer, opt_level=args.amp)

    use_dp = device == 'cuda' and torch.cuda.device_count() > 1
    if use_dp:
        model = nn.DataParallel(model)

    scheduler = None
    if args.sched == 'cycle':
        steps_per_epoch = math.ceil(len(loader) / max(getattr(args, 'grad_accum', 1), 1))
        scheduler = CycleScheduler(
            optimizer, args.lr, n_iter=steps_per_epoch * args.epoch, momentum=None
        )
        if ckpt.get('scheduler') is not None:
            scheduler.load_state_dict(ckpt['scheduler'])

    scaler = (
        torch.amp.GradScaler('cuda')
        if getattr(args, 'fp16', False) and device == 'cuda'
        else None
    )

    start_epoch = ckpt.get('epoch', 0)
    if start_epoch == 0 and ckpt_path is not None:
        m = re.search(rf'pixelsnail_{re.escape(args.hier)}_(\d+)\.pt$', ckpt_path)
        if m:
            start_epoch = int(m.group(1))
            if scheduler is not None and ckpt.get('scheduler') is None:
                for _ in range(start_epoch * len(loader)):
                    scheduler.step()
    best_nll = ckpt.get('best_nll', float('inf'))

    if ckpt_path is not None:
        print(f'Resumed PixelSNAIL ({args.hier}) from {ckpt_path} at epoch {start_epoch}')

    metrics_path = os.path.join(args.ckpt_dir, f'pixelsnail_{args.hier}_metrics.csv')
    if not os.path.exists(metrics_path):
        with open(metrics_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    'epoch',
                    'train_nll',
                    'train_bpd',
                    'train_acc',
                    'val_nll',
                    'val_bpd',
                    'val_acc',
                    'lr',
                ]
            )

    for i in range(start_epoch, args.epoch):
        train_nll, train_bpd, train_acc = train(
            args, i, loader, model, optimizer, scheduler, device, scaler=scaler
        )
        val_nll, val_bpd, val_acc = (
            evaluate(args, val_loader, model, device)
            if val_loader is not None
            else (None, None, None)
        )

        lr = optimizer.param_groups[0]['lr']
        val_str = (
            f'; val nll: {val_nll:.5f} ({val_bpd:.3f} bpd); val acc: {val_acc:.5f}'
            if val_nll is not None
            else ''
        )
        print(
            f'[Epoch {i + 1}/{args.epoch}] train nll: {train_nll:.5f} '
            f'({train_bpd:.3f} bpd); train acc: {train_acc:.5f}{val_str}'
        )

        with open(metrics_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    i + 1,
                    f'{train_nll:.6f}',
                    f'{train_bpd:.6f}',
                    f'{train_acc:.6f}',
                    f'{val_nll:.6f}' if val_nll is not None else '',
                    f'{val_bpd:.6f}' if val_bpd is not None else '',
                    f'{val_acc:.6f}' if val_acc is not None else '',
                    f'{lr:.6f}',
                ]
            )

        raw_model = model.module if use_dp else model
        state = {'model': raw_model.state_dict(), 'args': args}

        log_path = os.path.join(args.ckpt_dir, f'pixelsnail_{args.hier}_save_errors.log')
        score = val_nll if val_nll is not None else train_nll
        if score < best_nll:
            if safe_torch_save(
                state,
                os.path.join(args.ckpt_dir, f'pixelsnail_{args.hier}_best.pt'),
                epoch=i + 1,
                log_path=log_path,
            ):
                best_nll = score

        safe_torch_save(
            {
                'epoch': i + 1,
                'model': raw_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict() if scheduler is not None else None,
                'best_nll': best_nll,
                'args': args,
            },
            os.path.join(args.ckpt_dir, f'pixelsnail_{args.hier}_last.pt'),
            epoch=i + 1,
            log_path=log_path,
        )
