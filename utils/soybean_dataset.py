from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd

class SoybeanDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

        self.classes = sorted(self.df["disease"].unique())
        self.clase_a_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.df.loc[idx, "path"]
        class_type = self.df.loc[idx, "disease"]

        image = Image.open(path).convert("RGB")

        if self.transform:
            image =  self.transform(image)

        label = self.clase_a_idx[class_type]

        return image, label



