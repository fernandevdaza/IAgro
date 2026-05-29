import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from preprocessing.preprocessing import Preprocessor
from utils.soybean_dataset import SoybeanDataset

# ── 1. Datos ────────────────────────────────
Preprocessor.split_csv_into_train_val("common/dataset_info.csv")

train_ds = SoybeanDataset("common/splits/train.csv", transform=Preprocessor.resnet_train_resize())
val_ds   = SoybeanDataset("common/splits/val.csv",   transform=Preprocessor.resnet_val_resize())
test_ds  = SoybeanDataset("common/splits/test.csv",  transform=Preprocessor.resnet_val_resize())

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)

print(f"Clases: {train_ds.classes}")
print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

# ── 2. Modelo ───────────────────────────────
NUM_CLASES = len(train_ds.classes)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

modelo = models.resnet50(weights="IMAGENET1K_V1")

for param in modelo.parameters():
    param.requires_grad = False

modelo.fc = nn.Linear(2048, NUM_CLASES)
modelo = modelo.to(device)

print(f"Modelo listo en: {device} | Clases: {NUM_CLASES}")

# ── 3. Prueba rápida ────────────────────────
with torch.no_grad():
    imgs, lbls = next(iter(train_loader))
    salida = modelo(imgs.to(device))
    print(f"Input: {imgs.shape} | Output: {salida.shape}")
    print("✅ Pipeline funcionando\n")

# ── 4. Loop de entrenamiento ────────────────
def entrenar(modelo, train_loader, val_loader, optimizador, scheduler,
             epochs, mejor_val_acc=0.0, tag="fase1"):

    criterio = nn.CrossEntropyLoss()

    for epoch in range(epochs):

        # TRAIN
        modelo.train()
        train_loss, train_correct = 0.0, 0

        for imagenes, labels in train_loader:
            imagenes, labels = imagenes.to(device), labels.to(device)

            optimizador.zero_grad()
            salida = modelo(imagenes)
            loss   = criterio(salida, labels)
            loss.backward()
            optimizador.step()

            train_loss    += loss.item() * imagenes.size(0)
            train_correct += (salida.argmax(1) == labels).sum().item()

        train_loss /= len(train_loader.dataset)
        train_acc   = train_correct / len(train_loader.dataset)

        # VALIDACIÓN
        modelo.eval()
        val_loss, val_correct = 0.0, 0

        with torch.no_grad():
            for imagenes, labels in val_loader:
                imagenes, labels = imagenes.to(device), labels.to(device)

                salida = modelo(imagenes)
                loss   = criterio(salida, labels)

                val_loss    += loss.item() * imagenes.size(0)
                val_correct += (salida.argmax(1) == labels).sum().item()

        val_loss /= len(val_loader.dataset)
        val_acc   = val_correct / len(val_loader.dataset)

        scheduler.step()

        print(f"[{tag}] Epoch {epoch+1}/{epochs} "
              f"| Train loss: {train_loss:.4f}  acc: {train_acc:.4f} "
              f"| Val loss: {val_loss:.4f}  acc: {val_acc:.4f}")

        if val_acc > mejor_val_acc:
            mejor_val_acc = val_acc
            os.makedirs("common/checkpoints", exist_ok=True)
            torch.save(modelo.state_dict(), "common/checkpoints/best_model.pth")
            print(f"  ✅ Mejor modelo guardado (val_acc={val_acc:.4f})")

    return mejor_val_acc


# ── 5. Fase 1: Feature extraction (solo fc) ─
print("=" * 55)
print("FASE 1 — Feature extraction (solo capa final)")
print("=" * 55)

optimizador = torch.optim.Adam(modelo.fc.parameters(), lr=1e-3)
scheduler   = torch.optim.lr_scheduler.StepLR(optimizador, step_size=3, gamma=0.1)

mejor_acc = entrenar(modelo, train_loader, val_loader,
                     optimizador, scheduler, epochs=10, tag="fase1")


# ── 6. Fase 2: Fine-tuning (layer3 + layer4 + fc) ──
print("\n" + "=" * 55)
print("FASE 2 — Fine-tuning (capas profundas + fc)")
print("=" * 55)

for param in modelo.layer3.parameters():
    param.requires_grad = True
for param in modelo.layer4.parameters():
    param.requires_grad = True

optimizador = torch.optim.Adam([
    {"params": modelo.layer3.parameters(), "lr": 1e-5},
    {"params": modelo.layer4.parameters(), "lr": 1e-5},
    {"params": modelo.fc.parameters(),     "lr": 1e-4},
])
scheduler = torch.optim.lr_scheduler.StepLR(optimizador, step_size=3, gamma=0.1)

mejor_acc = entrenar(modelo, train_loader, val_loader,
                     optimizador, scheduler, epochs=10,
                     mejor_val_acc=mejor_acc, tag="fase2")

print(f"\nEntrenamiento completo. Mejor val_acc: {mejor_acc:.4f}")
print("Modelo guardado en: common/checkpoints/best_model.pth")