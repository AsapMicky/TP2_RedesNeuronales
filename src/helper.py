import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import io
import mlflow
import mlflow.pytorch
from torch.utils.tensorboard import SummaryWriter
import torchvision.utils as vutils

def plot_to_tensorboard(fig, writer, tag, step):
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    buf.seek(0)
    image = Image.open(buf).convert("RGB")
    image = np.array(image)
    image = torch.tensor(image).permute(2, 0, 1) / 255.0
    writer.add_image(tag, image, global_step=step)
    plt.close(fig)


def count_parameters(model): 
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Función para matriz de confusión y clasificación

class CustomImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        self.image_paths = []
        self.labels = []

        class_names = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

        for cls in class_names:
            cls_dir = os.path.join(root_dir, cls)
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.image_paths.append(os.path.join(cls_dir, fname))
                    self.labels.append(cls)

        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(self.labels)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        label = self.labels[idx]

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        return image, label

class MLPClassifier(nn.Module):
    def __init__(self, input_size=64*64*3, dropout = 0.0, num_classes=10):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 512),
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)

    # Actividad sección 8: inicialización manual de pesos.
    # init = "he" (Kaiming, recomendada para ReLU), "xavier" o "uniform".
    def init_weights(self, init="he"):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if init == "he":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                elif init == "xavier":
                    nn.init.xavier_uniform_(m.weight)
                elif init == "uniform":
                    nn.init.uniform_(m.weight, -0.1, 0.1)
                nn.init.zeros_(m.bias)
        return self


class MLPClassifierBN(nn.Module):
    """Variante de la MLP con BatchNorm (actividad sección 7).
    BatchNorm1d va después de cada Linear y antes de la activación."""
    def __init__(self, input_size=64*64*3, dropout=0.0, num_classes=10):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.model(x)

    def init_weights(self, init="he"):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if init == "he":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                elif init == "xavier":
                    nn.init.xavier_uniform_(m.weight)
                elif init == "uniform":
                    nn.init.uniform_(m.weight, -0.1, 0.1)
                nn.init.zeros_(m.bias)
        return self

class CNNClassifier(nn.Module):
    # batchnorm=True agrega BatchNorm2d después de cada Conv2d (actividad sección 7).
    def __init__(self, input_size, dropout = 0.0, num_classes=10, batchnorm=False):
        super().__init__()
        layers = [
            nn.Conv2d(3,16,3, padding = 1, padding_mode = "reflect"),
        ]
        if batchnorm:
            layers.append(nn.BatchNorm2d(16))
        layers += [
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
            nn.Conv2d(16,32,3, padding = 1, padding_mode = "reflect"),
        ]
        if batchnorm:
            layers.append(nn.BatchNorm2d(32))
        layers += [
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
            nn.Flatten(),
            nn.Linear((input_size//4)**2*32, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

    def init_weights(self, init="he"):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                if init == "he":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                elif init == "xavier":
                    nn.init.xavier_uniform_(m.weight)
                elif init == "uniform":
                    nn.init.uniform_(m.weight, -0.1, 0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        return self


class AlexNetMini(nn.Module):
    """CNN inspirada en AlexNet (Krizhevsky et al., 2012), adaptada al dataset
    de lesiones (chico y de baja resolución). TP2: la consigna recomienda
    "basarse en la topología vista como AlexNet".

    Se conservan los principios de diseño de AlexNet:
      - 5 capas convolucionales con cantidad de filtros creciente.
      - Primer filtro grande (11x11) con stride para reducir rápido el espacial.
      - MaxPool tras los bloques 1, 2 y 5.
      - AdaptiveAvgPool a 6x6 (como la implementación de torchvision) => robusto
        al tamaño de entrada.
      - Clasificador denso con Dropout (la regularización estrella de AlexNet).

    Diferencias deliberadas respecto del original:
      - `batchnorm=True` agrega BatchNorm2d después de cada Conv2d. AlexNet usaba
        Local Response Normalization (LRN); BatchNorm es el reemplazo moderno y
        estabiliza/acelera el entrenamiento.
      - `fc_size` configurable (el original usa 4096; con ~600 imágenes eso
        sobreajusta muchísimo, así que por defecto lo achicamos a 1024).
    """

    def __init__(self, num_classes=9, input_size=128, dropout=0.5,
                 batchnorm=True, fc_size=1024):
        super().__init__()
        self.input_size = input_size

        def conv_block(in_c, out_c, k, stride=1, pad=0, pool=False):
            layers = [nn.Conv2d(in_c, out_c, k, stride=stride, padding=pad)]
            if batchnorm:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            if pool:
                layers.append(nn.MaxPool2d(kernel_size=3, stride=2))
            return layers

        features = []
        features += conv_block(3,   64, k=11, stride=4, pad=2, pool=True)   # bloque 1
        features += conv_block(64,  192, k=5,  stride=1, pad=2, pool=True)  # bloque 2
        features += conv_block(192, 384, k=3,  stride=1, pad=1)             # bloque 3
        features += conv_block(384, 256, k=3,  stride=1, pad=1)             # bloque 4
        features += conv_block(256, 256, k=3,  stride=1, pad=1, pool=True)  # bloque 5
        self.features = nn.Sequential(*features)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256 * 6 * 6, fc_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_size, fc_size),
            nn.ReLU(inplace=True),
            nn.Linear(fc_size, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def init_weights(self, init="he"):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                if init == "he":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                elif init == "xavier":
                    nn.init.xavier_uniform_(m.weight)
                elif init == "uniform":
                    nn.init.uniform_(m.weight, -0.1, 0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        return self

