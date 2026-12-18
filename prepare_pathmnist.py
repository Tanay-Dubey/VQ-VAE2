import argparse
from collections import defaultdict
import os

from medmnist import PathMNIST
from tqdm import tqdm


def export_split(split, out_dir, max_per_class, size=224, ext='png'):
    ds = PathMNIST(split=split, size=size, download=True)
    counts = defaultdict(int)
    n_classes = len(ds.info['label'])

    for idx, (img, label) in enumerate(tqdm(ds, desc=f'Exporting {split}')):
        cls_id = int(label[0])
        if max_per_class > 0 and counts[cls_id] >= max_per_class:
            if len(counts) == n_classes and all(
                counts[c] >= max_per_class for c in range(n_classes)
            ):
                break
            continue

        cls_dir = os.path.join(out_dir, split, str(cls_id))
        os.makedirs(cls_dir, exist_ok=True)
        out_path = os.path.join(cls_dir, f'{idx:05d}.{ext}')
        if not os.path.exists(out_path):
            tmp_path = os.path.join(cls_dir, f'.tmp_{idx:05d}.{ext}')
            img.save(tmp_path)
            os.replace(tmp_path, out_path)
        counts[cls_id] += 1

    total = sum(counts.values())
    print(f'{split}: exported {total} images -> {dict(sorted(counts.items()))}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', type=str, default='data/pathmnist')
    parser.add_argument('--train_per_class', type=int, default=1225)
    parser.add_argument('--val_per_class', type=int, default=200)
    parser.add_argument('--test_per_class', type=int, default=200)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--ext', type=str, default='png', choices=['png', 'jpg'])
    parser.add_argument(
        '--split', type=str, default='all', choices=['all', 'both', 'train', 'val', 'test']
    )
    args = parser.parse_args()

    if args.split in ('all', 'both', 'train'):
        export_split(
            'train', args.out_dir, args.train_per_class, size=args.size, ext=args.ext
        )
    if args.split in ('all', 'both', 'val'):
        export_split(
            'val', args.out_dir, args.val_per_class, size=args.size, ext=args.ext
        )
    if args.split in ('all', 'test'):
        export_split(
            'test', args.out_dir, args.test_per_class, size=args.size, ext=args.ext
        )
