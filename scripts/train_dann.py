import os, sys, argparse, json
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.vit_base_mae import ViTClassifier
from models.dann import DANNHead
from scripts.data_preprocessing import get_loaders

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (src_tr, src_val), (tgt_tr, tgt_val) = get_loaders(
        optical_dir=args.optical_dir, sar_dir=args.sar_dir,
        batch_size=args.batch, workers=args.workers, augment=True
    )
    num_classes = len(src_tr.dataset.dataset.classes)
    model = ViTClassifier(num_classes=num_classes).to(device)
    feat_dim = model.vit.config.hidden_size
    domain_head = DANNHead(feat_dim).to(device)
    ce = nn.CrossEntropyLoss()
    dce= nn.CrossEntropyLoss()
    opt = AdamW(list(model.parameters()) + list(domain_head.parameters()), lr=args.lr, weight_decay=1e-4)

    steps = 0
    for ep in range(args.epochs):
        model.train(); domain_head.train()
        pbar = tqdm(zip(src_tr, tgt_tr), total=min(len(src_tr), len(tgt_tr)), desc=f"DANN Epoch {ep+1}/{args.epochs}")
        for (sx, sy), (tx, _) in pbar:
            sx, sy, tx = sx.to(device), sy.to(device), tx.to(device)
            s_feat = model.features(sx)
            s_logits = model.classifier(s_feat)
            loss_cls = ce(s_logits, sy)
            t_feat = model.features(tx)
            alpha = min(1.0, 2.0 * (steps / (args.epochs * len(pbar))))
            s_dom = domain_head(s_feat, alpha)
            t_dom = domain_head(t_feat, alpha)
            s_lab = torch.zeros(s_dom.size(0), dtype=torch.long, device=device)
            t_lab = torch.ones(t_dom.size(0),  dtype=torch.long, device=device)
            loss_dom = dce(s_dom, s_lab) + dce(t_dom, t_lab)
            loss = loss_cls + args.lambda_adv * loss_dom
            opt.zero_grad(); loss.backward(); opt.step()
            steps += 1
            pbar.set_postfix(cls=float(loss_cls), dom=float(loss_dom))
    os.makedirs("models", exist_ok=True)
    ckpt = {
        "state_dict": model.state_dict(),
        "num_classes": num_classes,
        "class_names": src_tr.dataset.dataset.classes
    }
    torch.save(ckpt, "models/vit_dann.pth")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--optical_dir", default="data/sample_optical")
    ap.add_argument("--sar_dir",     default="data/sample_sar")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch",  type=int, default=32)
    ap.add_argument("--lr",     type=float, default=1e-4)
    ap.add_argument("--lambda_adv", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=2)
    main(ap.parse_args())
