import argparse
import os

from medmnist import PathMNIST
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm


class MedMNISTWrapper(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, label = self.ds[idx]
        return img, int(label[0])


def build_resnet50(n_classes):
    try:
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    except AttributeError:
        model = models.resnet50(pretrained=True)

    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


@torch.no_grad()
def evaluate(loader, model, device):
    model.eval()
    correct = 0
    total = 0

    for img, label in loader:
        img = img.to(device)
        label = label.to(device)
        logits = model(img)
        pred = logits.argmax(dim=1)
        correct += (pred == label).sum().item()
        total += label.numel()

    model.train()
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--epoch', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--out', type=str, default='checkpoint/classifier_best.pt')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.Resize(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    if args.data_path is not None:
        train_ds = datasets.ImageFolder(
            os.path.join(args.data_path, 'train'), transform=train_tf
        )
        val_ds = datasets.ImageFolder(
            os.path.join(args.data_path, 'val'), transform=val_tf
        )
        n_classes = len(train_ds.classes)
    else:
        raw_train = PathMNIST(split='train', size=224, download=True, transform=train_tf)
        raw_val = PathMNIST(split='val', size=224, download=True, transform=val_tf)
        n_classes = len(raw_train.info['label'])
        train_ds = MedMNISTWrapper(raw_train)
        val_ds = MedMNISTWrapper(raw_val)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False, num_workers=4
    )

    model = build_resnet50(n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch)

    best_acc = 0.0

    for epoch in range(args.epoch):
        model.train()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{args.epoch}')
        loss_sum = 0.0
        n_items = 0

        for img, label in pbar:
            img = img.to(device)
            label = label.to(device)

            optimizer.zero_grad()
            logits = model(img)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * label.numel()
            n_items += label.numel()
            pbar.set_description(
                f'Epoch {epoch + 1}/{args.epoch}; loss: {loss_sum / n_items:.4f}'
            )

        scheduler.step()
        val_acc = evaluate(val_loader, model, device)
        print(f'[Epoch {epoch + 1}] train loss: {loss_sum / n_items:.4f}; val acc: {val_acc:.4f}')

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {'model': model.state_dict(), 'n_classes': n_classes, 'val_acc': val_acc},
                args.out,
            )
            print(f'Saved best classifier ({val_acc:.4f}) -> {args.out}')


if __name__ == '__main__':
    main()
