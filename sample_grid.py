import argparse
import math
import os

import torch
from torchvision.utils import save_image

from sample import load_classifier, load_model, sample_model, score_samples


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vqvae', type=str, required=True)
    parser.add_argument('--top', type=str, required=True)
    parser.add_argument('--bottom', type=str, required=True)
    parser.add_argument('--per_class', type=int, default=10)
    parser.add_argument('--temp', type=float, default=1.0)
    parser.add_argument('--reject_rate', type=float, default=0.0)
    parser.add_argument(
        '--classifier', type=str, default='resnet50', choices=['resnet50', 'inception_v3']
    )
    parser.add_argument('--classifier_ckpt', type=str, default=None)
    parser.add_argument('--out', type=str, default='plots/samples_all_classes.png')
    parser.add_argument('--save_per_class', action='store_true')
    args = parser.parse_args()

    if not 0.0 <= args.reject_rate < 1.0:
        raise ValueError('--reject_rate must be in [0.0, 1.0)')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    model_vqvae = load_model('vqvae', args.vqvae, device)
    model_top = load_model('pixelsnail_top', args.top, device)
    model_bottom = load_model('pixelsnail_bottom', args.bottom, device)

    if model_top.class_embed is None:
        raise ValueError('Top prior is unconditional; class-conditional priors required')

    n_classes = model_top.class_embed.num_embeddings
    candidates_per_class = (
        math.ceil(args.per_class / (1.0 - args.reject_rate))
        if args.reject_rate > 0.0
        else args.per_class
    )

    classifier = None
    if args.reject_rate > 0.0:
        classifier, clf_size = load_classifier(
            args.classifier,
            device,
            n_classes=n_classes,
            ckpt_path=args.classifier_ckpt,
        )

    all_rows = []
    for cls_id in range(n_classes):
        print(f'Sampling class {cls_id}/{n_classes - 1} ({candidates_per_class} candidates)...')
        labels = torch.full(
            (candidates_per_class,), cls_id, dtype=torch.int64, device=device
        )

        top_s = sample_model(
            model_top, device, candidates_per_class, [32, 32], args.temp, label=labels
        )
        bot_s = sample_model(
            model_bottom,
            device,
            candidates_per_class,
            [64, 64],
            args.temp,
            condition=top_s,
            label=labels,
        )
        decoded = model_vqvae.decode_code(top_s, bot_s).clamp(-1, 1)

        if classifier is not None:
            scores = score_samples(classifier, decoded, labels, clf_size)
            keep_idx = torch.topk(scores, k=args.per_class).indices
            decoded = decoded[keep_idx]
            print(f'  class {cls_id} kept mean conf: {scores[keep_idx].mean():.4f}')

        if args.save_per_class:
            cls_path = os.path.join(
                os.path.dirname(args.out) or '.', f'samples_class_{cls_id}.png'
            )
            save_image(
                decoded, cls_path, nrow=args.per_class, normalize=True, value_range=(-1, 1)
            )

        all_rows.append(decoded.cpu())

    grid = torch.cat(all_rows, dim=0)
    save_image(grid, args.out, nrow=args.per_class, normalize=True, value_range=(-1, 1))
    print(f'Saved {n_classes}x{args.per_class} class grid -> {args.out}')


if __name__ == '__main__':
    main()
