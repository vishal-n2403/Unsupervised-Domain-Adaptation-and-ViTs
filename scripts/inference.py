import os, sys, argparse
import torch
from PIL import Image
from torchvision import transforms

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.vit_base_mae import ViTClassifier

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tfm = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    ])
    ckpt = torch.load(args.model, map_location=device)
    model = ViTClassifier(num_classes=ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()

    img = Image.open(args.image).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1).cpu().squeeze(0)
        pred = int(torch.argmax(prob).item())
    classes = ckpt.get("class_names", [])
    label = classes[pred] if classes and pred < len(classes) else str(pred)
    print(f"Pred: {label}  Probs: {prob.tolist()}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    main(ap.parse_args())
