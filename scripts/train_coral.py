import os, sys, argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.vit_base_mae import ViTClassifier
from models.coral import coral_loss
from scripts.data_preprocessing import get_loaders

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (src_tr, src_val), (tgt_tr, tgt_val) = get_loaders(
        optical_dir=args.optical_dir, sar_dir=args.sar_dir,
        batch_size=args.batch, workers=args.workers, augment=True
    )
    num_classes = len(src_tr.dataset.dataset.classes)
    model = ViTClassifier(num_classes=num_classes).to(device)
    ce = nn.CrossEntropyLoss()
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for ep in range(args.epochs):
        model.train()
        pbar = tqdm(zip(src_tr, tgt_tr), total=min(len(src_tr), len(tgt_tr)), desc=f"CORAL Epoch {ep+1}/{args.epochs}")
        for (sx, sy), (tx, _) in pbar:
            sx, sy, tx = sx.to(device), sy.to(device), tx.to(device)
            s_feat = model.features(sx)
            t_feat = model.features(tx)
            s_logits = model.classifier(s_feat)
            loss_cls = ce(s_logits, sy)
            loss_coral = coral_loss(s_feat, t_feat)
            loss = loss_cls + args.gamma * loss_coral
            opt.zero_grad(); loss.backward(); opt.step()
            pbar.set_postfix(cls=float(loss_cls), coral=float(loss_coral))
    os.makedirs("models", exist_ok=True)
    ckpt = {
        "state_dict": model.state_dict(),
        "num_classes": num_classes,
        "class_names": src_tr.dataset.dataset.classes
    }
    torch.save(ckpt, "models/vit_coral.pth")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--optical_dir", default="data/sample_optical")
    ap.add_argument("--sar_dir",     default="data/sample_sar")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch",  type=int, default=32)
    ap.add_argument("--lr",     type=float, default=1e-4)
    ap.add_argument("--gamma",  type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=2)
    main(ap.parse_args())
