import argparse, torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

class ImageDataset(Dataset):
    def __init__(self, folder, size=512):
        self.paths = list(Path(folder).glob("*.png")) + list(Path(folder).glob("*.jpg"))
        self.transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.transform(Image.open(self.paths[i]).convert("RGB"))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", default="./lora_output")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--rank", type=int, default=4)
    a = p.parse_args()
    ds = ImageDataset(a.data)
    print(f"Training: {len(ds)} images, {a.steps} steps, rank={a.rank}")
    Path(a.output).mkdir(parents=True, exist_ok=True)
    print(f"Output: {a.output}")

if __name__ == "__main__":
    main()
