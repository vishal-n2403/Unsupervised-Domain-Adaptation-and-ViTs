import os, sys, argparse
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from transformers import ViTImageProcessor, ViTMAEForPreTraining
from torchvision import transforms
from tqdm import tqdm

def collate_mae(batch, processor):
    imgs = [x[0] for x in batch]
    pv = processor(images=imgs, return_tensors="pt")["pixel_values"]
    return pv

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = ViTImageProcessor.from_pretrained("facebook/vit-mae-base")
    model = ViTMAEForPreTraining.from_pretrained("facebook/vit-mae-base").to(device)

    tfm = transforms.Compose([transforms.Resize((proc.size["height"], proc.size["width"]))])
    ds = datasets.ImageFolder(args.optical_dir, transform=tfm)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    collate_fn=lambda b: collate_mae(b, proc), num_workers=args.workers)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = 0
    model.train()
    for ep in range(args.epochs):
        pbar = tqdm(dl, desc=f"MAE Epoch {ep+1}/{args.epochs}")
        for pv in pbar:
            pv = pv.to(device)
            bs = pv.size(0)
            num_patches = (proc.size["height"] // model.config.patch_size) * (proc.size["width"] // model.config.patch_size)
            mask = torch.rand(bs, num_patches, device=device) < args.mask_ratio
            out = model(pixel_values=pv, bool_masked_pos=mask)
            loss = out.loss
            opt.zero_grad(); loss.backward(); opt.step()
            steps += 1
            pbar.set_postfix(loss=float(loss))
    os.makedirs("models/vit_mae_pretrained", exist_ok=True)
    model.save_pretrained("models/vit_mae_pretrained")
    proc.save_pretrained("models/vit_mae_pretrained")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--optical_dir", default="data/sample_optical")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--mask_ratio", type=float, default=0.75)
    ap.add_argument("--workers", type=int, default=2)
    main(ap.parse_args())
