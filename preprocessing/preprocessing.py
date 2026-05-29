from torchvision import transforms
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
import pandas as pd
class Preprocessor(BaseModel):

    @staticmethod
    def resnet_train_resize() -> transforms.Compose:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
        ])

        return transform

    @staticmethod
    def resnet_val_resize() -> transforms.Compose:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
        ])

        return transform

    @staticmethod
    def split_csv_into_train_val(csv_path, output_dir="common/splits", seed=42):
        df = pd.read_csv(csv_path)

        df["disease"] = df["disease"].replace({
            "unused_healthy": "healthy",
            "unused_soybean_rust": "soybean_rust",
            "unused_cercospora_leaf_blight": "cercospora_leaf_blight"
        })

        print(f"Total imágenes: {len(df)}")
        print(f"Clases: {df['disease'].value_counts().to_string()}\n")

        df_trainval, df_test = train_test_split(
            df,
            test_size=0.15,
            stratify=df["disease"],
            random_state=seed
        )

        df_train, df_val = train_test_split(
            df_trainval,
            test_size=0.1765,
            stratify=df_trainval["disease"],
            random_state=seed
        )

        import os
        os.makedirs(output_dir, exist_ok=True)

        df_train.to_csv(f"{output_dir}/train.csv", index=False)
        df_val.to_csv(f"{output_dir}/val.csv", index=False)
        df_test.to_csv(f"{output_dir}/test.csv", index=False)

        print(f"Train : {len(df_train)} ({len(df_train) / len(df) * 100:.1f}%)")
        print(f"Val   : {len(df_val)}   ({len(df_val) / len(df) * 100:.1f}%)")
        print(f"Test  : {len(df_test)}  ({len(df_test) / len(df) * 100:.1f}%)")
        print(f"\nGuardado en /{output_dir}")
