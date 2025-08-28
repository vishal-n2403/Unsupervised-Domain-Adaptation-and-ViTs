import os, sys, argparse
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score, confusion_matrix
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.vit_base_mae import ViTClassifier

def miou_from_confmat(cm):
    ious = []
    for i in range(len(cm)):
        tp = cm[i,i]
        fp = cm[:,i].sum() - tp
        fn = cm[i,:].sum() - tp
        denom = tp + fp + fn
        if denom == 0: ious.append(0.0)
        else: ious.append(tp / denom)
    return float(np.mean(ious))

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tfm = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    ])
    ds = datasets.ImageFolder(args.data_dir, transform=tfm)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=2)
    ckpt = torch.load(args.model, map_location=device)
    model = ViTClassifier(num_classes=ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1).cpu().numpy()
            y_pred.extend(list(pred)); y_true.extend(list(y.numpy()))

    acc = accuracy_score(y_true, y_pred)
    prec= precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    kap = cohen_kappa_score(y_true, y_pred)
    cm  = confusion_matrix(y_true, y_pred, labels=list(range(ckpt["num_classes"])))
    miou= miou_from_confmat(cm)

    print(f"Accuracy {acc:.4f}")
    print(f"Precision {prec:.4f}  Recall {rec:.4f}  F1 {f1:.4f}")
    print(f"Kappa {kap:.4f}  mIoU {miou:.4f}")
    print("Classes:", ds.classes)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--batch", type=int, default=64)
    main(ap.parse_args())
