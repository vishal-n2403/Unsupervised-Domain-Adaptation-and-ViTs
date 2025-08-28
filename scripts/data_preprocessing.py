import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

def _tfms(augment=False):
    aug = []
    if augment:
        aug += [transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip()]
    else:
        aug += [transforms.Resize((224, 224))]
    aug += [transforms.ToTensor(),
            transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])]
    return transforms.Compose(aug)

def get_loaders(
    optical_dir="data/sample_optical",
    sar_dir="data/sample_sar",
    batch_size=32,
    val_split=0.1,
    workers=2,
    augment=True,
):
    src_ds = datasets.ImageFolder(optical_dir, transform=_tfms(augment))
    tgt_ds = datasets.ImageFolder(sar_dir,     transform=_tfms(augment))

    def split(ds):
        n_val = max(1, int(len(ds) * val_split))
        n_tr  = len(ds) - n_val
        return random_split(ds, [n_tr, n_val])

    src_tr, src_val = split(src_ds)
    tgt_tr, tgt_val = split(tgt_ds)

    src_tr_loader = DataLoader(src_tr,  batch_size=batch_size, shuffle=True,  num_workers=workers)
    src_val_loader= DataLoader(src_val, batch_size=batch_size, shuffle=False, num_workers=workers)
    tgt_tr_loader = DataLoader(tgt_tr,  batch_size=batch_size, shuffle=True,  num_workers=workers)
    tgt_val_loader= DataLoader(tgt_val, batch_size=batch_size, shuffle=False, num_workers=workers)

    return (src_tr_loader, src_val_loader), (tgt_tr_loader, tgt_val_loader)
