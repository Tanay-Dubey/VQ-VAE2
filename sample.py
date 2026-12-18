import argparse
import math
import os

import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.utils import save_image
from tqdm import tqdm

from vqvae import VQVAE
from pixelsnail import PixelSNAIL


@torch.no_grad()
def sample_model(
    model, device, batch, size, temperature, condition=None, label=None
):
    row = torch.zeros(batch, *size, dtype=torch.int64).to(device)
    cache = {}

    for i in tqdm(range(size[0])):
        for j in range(size[1]):
            out, cache = model(
                row[:, : i + 1, :], condition=condition, label=label, cache=cache
            )
            prob = torch.softmax(out[:, :, i, j] / temperature, 1)
            sample = torch.multinomial(prob, 1).squeeze(-1)
            row[:, i, j] = sample

    return row


def load_model(model, checkpoint, device):
    ckpt = torch.load(os.path.join('checkpoint', checkpoint), map_location=device,weights_only=False)

    if 'args' in ckpt:
        args = ckpt['args']

    if model == 'vqvae':
        model = VQVAE()

    elif model == 'pixelsnail_top':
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
            n_cond_class=getattr(args, 'n_cond_class', 0),
        )

    elif model == 'pixelsnail_bottom':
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
            n_cond_class=getattr(args, 'n_cond_class', 0),
        )

    if 'model' in ckpt:
        ckpt = ckpt['model']

    model.load_state_dict(ckpt)
    model = model.to(device)
    model.eval()

    return model


def load_classifier(name, device, n_classes=None, ckpt_path=None):
    use_pretrained = ckpt_path is None

    if name == 'resnet50':
        input_size = 224
        try:
            weights = models.ResNet50_Weights.DEFAULT if use_pretrained else None
            clf = models.resnet50(weights=weights)
        except AttributeError:
            clf = models.resnet50(pretrained=use_pretrained)
        if n_classes is not None and clf.fc.out_features != n_classes:
            clf.fc = torch.nn.Linear(clf.fc.in_features, n_classes)

    elif name == 'inception_v3':
        input_size = 299
        try:
            weights = models.Inception_V3_Weights.DEFAULT if use_pretrained else None
            clf = models.inception_v3(weights=weights, aux_logits=False)
        except (AttributeError, TypeError):
            clf = models.inception_v3(pretrained=use_pretrained)
            clf.aux_logits = False
        if n_classes is not None and clf.fc.out_features != n_classes:
            clf.fc = torch.nn.Linear(clf.fc.in_features, n_classes)

    else:
        raise ValueError(f'Unsupported classifier: {name}')

    if ckpt_path is not None:
        state = torch.load(ckpt_path, map_location=device)
        if 'model' in state:
            state = state['model']
        clf.load_state_dict(state)

    clf = clf.to(device)
    clf.eval()
    return clf, input_size


@torch.no_grad()
def score_samples(classifier, images, labels, input_size):
    x = (images.clamp(-1, 1) + 1) * 0.5
    if x.shape[-2:] != (input_size, input_size):
        x = F.interpolate(
            x, size=(input_size, input_size), mode='bilinear', align_corners=False
        )

    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (x - mean) / std

    logits = classifier(x)
    probs = torch.softmax(logits, dim=1)
    return probs[torch.arange(x.shape[0], device=x.device), labels]


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--vqvae', type=str)
    parser.add_argument('--top', type=str)
    parser.add_argument('--bottom', type=str)
    parser.add_argument('--temp', type=float, default=1.0)
    parser.add_argument('--class_id', type=int, default=None)
    parser.add_argument('--reject_rate', type=float, default=0.0)
    parser.add_argument(
        '--classifier', type=str, default='resnet50', choices=['resnet50', 'inception_v3']
    )
    parser.add_argument('--classifier_ckpt', type=str, default=None)
    parser.add_argument('--sample_batch', type=int, default=0)
    parser.add_argument('filename', type=str)

    args = parser.parse_args()

    if not 0.0 <= args.reject_rate < 1.0:
        raise ValueError('--reject_rate must be in [0.0, 1.0)')

    model_vqvae = load_model('vqvae', args.vqvae, device)
    model_top = load_model('pixelsnail_top', args.top, device)
    model_bottom = load_model('pixelsnail_bottom', args.bottom, device)

    n_cond_class = (
        model_top.class_embed.num_embeddings
        if model_top.class_embed is not None
        else 0
    )

    total_candidates = (
        math.ceil(args.batch / (1.0 - args.reject_rate))
        if args.reject_rate > 0.0
        else args.batch
    )
    chunk_size = args.sample_batch if args.sample_batch > 0 else args.batch

    if n_cond_class > 0:
        if args.class_id is not None:
            all_labels = torch.full(
                (total_candidates,), args.class_id, dtype=torch.int64, device=device
            )
        else:
            all_labels = torch.randint(
                0, n_cond_class, (total_candidates,), dtype=torch.int64, device=device
            )
    else:
        all_labels = None

    if args.reject_rate > 0.0:
        if all_labels is not None:
            score_labels = all_labels
        elif args.class_id is not None:
            score_labels = torch.full(
                (total_candidates,), args.class_id, dtype=torch.int64, device=device
            )
        else:
            raise ValueError(
                'Rejection sampling requires conditional priors or --class_id'
            )

        classifier, clf_input_size = load_classifier(
            args.classifier,
            device,
            n_classes=n_cond_class if n_cond_class > 0 else None,
            ckpt_path=args.classifier_ckpt,
        )

    decoded_chunks = []
    score_chunks = []

    for start in range(0, total_candidates, chunk_size):
        end = min(start + chunk_size, total_candidates)
        cur_batch = end - start
        cur_labels = all_labels[start:end] if all_labels is not None else None

        top_sample = sample_model(
            model_top, device, cur_batch, [32, 32], args.temp, label=cur_labels
        )
        bottom_sample = sample_model(
            model_bottom,
            device,
            cur_batch,
            [64, 64],
            args.temp,
            condition=top_sample,
            label=cur_labels,
        )

        decoded = model_vqvae.decode_code(top_sample, bottom_sample).clamp(-1, 1)
        decoded_chunks.append(decoded)

        if args.reject_rate > 0.0:
            scores = score_samples(
                classifier, decoded, score_labels[start:end], clf_input_size
            )
            score_chunks.append(scores)

    decoded_sample = torch.cat(decoded_chunks, dim=0)

    if args.reject_rate > 0.0:
        all_scores = torch.cat(score_chunks, dim=0)
        keep_idx = torch.topk(all_scores, k=args.batch).indices
        kept_scores = all_scores[keep_idx]
        print(
            f'Rejection sampling: kept {args.batch}/{total_candidates} '
            f'(all mean={all_scores.mean():.4f}, kept mean={kept_scores.mean():.4f})'
        )
        decoded_sample = decoded_sample[keep_idx]

    save_image(decoded_sample, args.filename, normalize=True, value_range=(-1, 1))
