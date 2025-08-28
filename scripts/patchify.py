import os, argparse
from PIL import Image
import torch
from torchvision import transforms
from pathlib import Path

def patchify(img_tensor, patch=16):
    b, c, h, w = img_tensor.shape
    ph, pw = patch, patch
    assert h % ph == 0 and w % pw == 0
    x = img_tensor.unfold(2, ph, ph).unfold(3, pw, pw)  # b,c,nh,nw,ph,pw
    x = x.permute(0,2,3,1,4,5).contiguous()             # b,nh,nw,c,ph,pw
    nh, nw = h // ph, w // pw
    x = x.view(b, nh* nw, c*ph*pw)                      # b, N, P
    return x

def main(args):
    tfm = transforms.Compose([
        transforms.Resize((args.size, args.size)),
        transforms.ToTensor()
    ])
    in_root = Path(args.input)
    out_root= Path(args.output); out_root.mkdir(parents=True, exist_ok=True)
    paths = list(in_root.rglob("*.jpg")) + list(in_root.rglob("*.png"))
    for p in paths:
        img = Image.open(p).convert("RGB")
        ten = tfm(img).unsqueeze(0)
        patches = patchify(ten, patch=args.patch).squeeze(0)
        out = out_root / (p.stem + ".pt")
        torch.save(patches, out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--patch", type=int, default=16)
    main(ap.parse_args())
