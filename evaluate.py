import argparse
import json
import math
import os

import numpy as np
from scipy import linalg
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

from sample import load_classifier, load_model, sample_model, score_samples


def load_inception_extractor(device):
    try:
        inception = models.inception_v3(
            weights=models.Inception_V3_Weights.DEFAULT
        )
    except AttributeError:
        inception = models.inception_v3(pretrained=True)

    inception.aux_logits = False
    inception = inception.to(device)
    inception.eval()

    feats = []

    def hook(_module, _inp, out):
        feats.append(out.flatten(1))

    handle = inception.avgpool.register_forward_hook(hook)
    return inception, feats, handle


@torch.no_grad()
def extract_inception_stats(inception, feats_buf, images_tensor, batch_size, device):
    all_feats = []
    all_probs = []

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    for start in range(0, images_tensor.shape[0], batch_size):
        batch = images_tensor[start : start + batch_size].to(device)
        x = (batch.clamp(-1, 1) + 1) * 0.5
        x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
        x = (x - mean) / std

        feats_buf.clear()
        logits = inception(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        all_feats.append(feats_buf[0].cpu().numpy())
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())

    return np.concatenate(all_feats, axis=0), np.concatenate(all_probs, axis=0)


def compute_fid(feats1, feats2):
    mu1, sigma1 = np.mean(feats1, axis=0), np.cov(feats1, rowvar=False)
    mu2, sigma2 = np.mean(feats2, axis=0), np.cov(feats2, rowvar=False)

    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


def compute_inception_score(probs, splits=10):
    n = probs.shape[0]
    splits = min(splits, n)
    scores = []
    for k in range(splits):
        part = probs[k * n // splits : (k + 1) * n // splits]
        py = np.mean(part, axis=0, keepdims=True)
        kl = part * (np.log(part + 1e-10) - np.log(py + 1e-10))
        scores.append(np.exp(np.mean(np.sum(kl, axis=1))))
    return float(np.mean(scores)), float(np.std(scores))


def compute_precision_recall(real_feats, gen_feats, k=3):
    real_t = torch.from_numpy(real_feats).float()
    gen_t = torch.from_numpy(gen_feats).float()

    def manifold_radii(ref):
        dists = torch.cdist(ref, ref)
        radii = torch.topk(dists, k + 1, largest=False).values[:, -1]
        return radii

    real_radii = manifold_radii(real_t)
    gen_radii = manifold_radii(gen_t)

    dist_rg = torch.cdist(gen_t, real_t)
    precision = (dist_rg <= real_radii.unsqueeze(0)).any(dim=1).float().mean().item()

    dist_gr = torch.cdist(real_t, gen_t)
    recall = (dist_gr <= gen_radii.unsqueeze(0)).any(dim=1).float().mean().item()

    return precision, recall


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vqvae', type=str, required=True)
    parser.add_argument('--top', type=str, required=True)
    parser.add_argument('--bottom', type=str, required=True)
    parser.add_argument('--val_path', type=str, required=True)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--n_samples', type=int, default=500)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--temp', type=float, default=1.0)
    parser.add_argument('--reject_rate', type=float, default=0.0)
    parser.add_argument(
        '--classifier', type=str, default='resnet50', choices=['resnet50', 'inception_v3']
    )
    parser.add_argument('--classifier_ckpt', type=str, default=None)
    parser.add_argument('--cache_samples', type=str, default=None)
    parser.add_argument('--out', type=str, default='checkpoint/eval_results.json')
    args = parser.parse_args()

    if not 0.0 <= args.reject_rate < 1.0:
        raise ValueError('--reject_rate must be in [0.0, 1.0)')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model_vqvae = load_model('vqvae', args.vqvae, device)
    model_top = load_model('pixelsnail_top', args.top, device)
    model_bottom = load_model('pixelsnail_bottom', args.bottom, device)

    transform = transforms.Compose(
        [
            transforms.Resize(args.size),
            transforms.CenterCrop(args.size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )
    val_dataset = datasets.ImageFolder(args.val_path, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=args.batch, shuffle=False, num_workers=2)

    real_imgs = []
    recon_imgs = []
    mse_sum = 0.0
    n_val = 0

    for img, _ in tqdm(val_loader, desc='Evaluating VQ-VAE reconstructions'):
        img_dev = img.to(device)
        recon, _ = model_vqvae(img_dev)
        mse_sum += F.mse_loss(recon, img_dev).item() * img.shape[0]
        n_val += img.shape[0]
        if sum(x.shape[0] for x in real_imgs) < args.n_samples:
            real_imgs.append(img.cpu())
            recon_imgs.append(recon.clamp(-1, 1).cpu())

    val_mse = mse_sum / n_val
    real_tensor = torch.cat(real_imgs, dim=0)[: args.n_samples]
    recon_tensor = torch.cat(recon_imgs, dim=0)[: args.n_samples]

    n_cond_class = (
        model_top.class_embed.num_embeddings
        if model_top.class_embed is not None
        else 0
    )
    total_candidates = (
        math.ceil(args.n_samples / (1.0 - args.reject_rate))
        if args.reject_rate > 0.0
        else args.n_samples
    )

    if n_cond_class > 0:
        all_labels = torch.randint(
            0, n_cond_class, (total_candidates,), dtype=torch.int64, device=device
        )
    else:
        all_labels = None

    use_classifier = all_labels is not None and (
        args.reject_rate > 0.0 or args.classifier_ckpt is not None
    )
    if args.reject_rate > 0.0 and all_labels is None:
        raise ValueError('Rejection sampling requires class-conditional priors')

    if use_classifier:
        classifier, clf_size = load_classifier(
            args.classifier,
            device,
            n_classes=n_cond_class,
            ckpt_path=args.classifier_ckpt,
        )

    if args.cache_samples and os.path.exists(args.cache_samples):
        print(f'Loading cached generated samples from {args.cache_samples}...')
        cached = torch.load(args.cache_samples, map_location='cpu')
        gen_tensor = cached['gen_tensor']
        gen_clf_acc = cached.get('gen_clf_acc')
        gen_clf_conf = cached.get('gen_clf_conf')
    else:
        gen_chunks = []
        score_chunks = []
        pred_match_chunks = []

        mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        for start in range(0, total_candidates, args.batch):
            end = min(start + args.batch, total_candidates)
            cur_batch = end - start
            cur_labels = all_labels[start:end] if all_labels is not None else None

            top_s = sample_model(
                model_top, device, cur_batch, [32, 32], args.temp, label=cur_labels
            )
            bot_s = sample_model(
                model_bottom,
                device,
                cur_batch,
                [64, 64],
                args.temp,
                condition=top_s,
                label=cur_labels,
            )
            decoded = model_vqvae.decode_code(top_s, bot_s).clamp(-1, 1)
            gen_chunks.append(decoded.cpu())

            if use_classifier:
                scores = score_samples(classifier, decoded, cur_labels, clf_size)
                score_chunks.append(scores.cpu())

                clf_in = F.interpolate(
                    (decoded + 1) * 0.5,
                    size=(clf_size, clf_size),
                    mode='bilinear',
                    align_corners=False,
                )
                clf_in = (clf_in - mean_t) / std_t
                preds = classifier(clf_in).argmax(dim=1)
                pred_match_chunks.append((preds == cur_labels).cpu())

        gen_tensor = torch.cat(gen_chunks, dim=0)
        gen_clf_acc = None
        gen_clf_conf = None
        if use_classifier:
            all_scores = torch.cat(score_chunks, dim=0)
            all_matches = torch.cat(pred_match_chunks, dim=0)
            if args.reject_rate > 0.0:
                keep_idx = torch.topk(all_scores, k=args.n_samples).indices
                gen_tensor = gen_tensor[keep_idx]
                all_scores = all_scores[keep_idx]
                all_matches = all_matches[keep_idx]
            gen_clf_acc = float(all_matches.float().mean().item())
            gen_clf_conf = float(all_scores.mean().item())

        if args.cache_samples:
            os.makedirs(os.path.dirname(args.cache_samples) or '.', exist_ok=True)
            torch.save(
                {
                    'gen_tensor': gen_tensor,
                    'gen_clf_acc': gen_clf_acc,
                    'gen_clf_conf': gen_clf_conf,
                },
                args.cache_samples,
            )
            print(f'Saved generated samples cache -> {args.cache_samples}')

    inception, feats_buf, handle = load_inception_extractor(device)
    real_feats, _ = extract_inception_stats(
        inception, feats_buf, real_tensor, args.batch, device
    )
    recon_feats, _ = extract_inception_stats(
        inception, feats_buf, recon_tensor, args.batch, device
    )
    gen_feats, gen_probs = extract_inception_stats(
        inception, feats_buf, gen_tensor, args.batch, device
    )
    handle.remove()

    fid = compute_fid(real_feats, gen_feats)
    fid_star = compute_fid(recon_feats, gen_feats)
    recon_fid = compute_fid(real_feats, recon_feats)
    is_mean, is_std = compute_inception_score(gen_probs)
    precision, recall = compute_precision_recall(real_feats, gen_feats)

    results = {
        'val_vq_mse': val_mse,
        'n_samples': int(gen_tensor.shape[0]),
        'reject_rate': args.reject_rate,
        'inception_score_mean': is_mean,
        'inception_score_std': is_std,
        'fid': fid,
        'fid_star': fid_star,
        'recon_fid': recon_fid,
        'precision': precision,
        'recall': recall,
    }
    if gen_clf_acc is not None:
        results['gen_clf_acc'] = gen_clf_acc
        results['gen_clf_conf'] = gen_clf_conf

    print(json.dumps(results, indent=2))
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
