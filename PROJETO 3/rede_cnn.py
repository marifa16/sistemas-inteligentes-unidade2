import copy
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# CONFIGURAÇÕES GLOBAIS E REPRODUTIBILIDADE

RANDOM_STATE = 42
BATCH_SIZE = 64
N_EPOCHS = 30
LEARNING_RATE = 1e-3
NUM_CLASSES = 10

# Pasta onde este script está salvo - centraliza dados e figuras geradas
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dados_eurosat"


def fixar_sementes(seed: int = RANDOM_STATE) -> None:
    """Garante reprodutibilidade no Python, NumPy e PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SubsetComTransform(Dataset):
    """
    Wrapper de Subset que aplica transformações independentes a cada partição
    (permite data augmentation apenas no treino sem afetar validação e teste).
    """

    def __init__(
        self,
        dataset_base: Dataset,
        indices: np.ndarray,
        transform=None,
    ) -> None:
        self.dataset_base = dataset_base
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        imagem, rotulo = self.dataset_base[int(self.indices[idx])]
        if self.transform is not None:
            imagem = self.transform(imagem)
        return imagem, rotulo


def carregar_eurosat(data_dir: Path = DATA_DIR) -> datasets.EuroSAT:
    """Carrega (e baixa automaticamente, se necessário) o dataset EuroSAT RGB."""
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset = datasets.EuroSAT(root=str(data_dir), download=True)
    return dataset


def exibir_grade_amostras(
    dataset: datasets.EuroSAT,
    n_por_classe: int = 5,
    caminho_saida: Path | None = None,
) -> None:
    """Exibe e salva uma grade com 5 imagens de cada uma das 10 classes."""
    classes = dataset.classes
    targets = np.array(dataset.targets)
    rng = np.random.default_rng(RANDOM_STATE)

    fig, axes = plt.subplots(
        len(classes), n_por_classe, figsize=(n_por_classe * 2.1, len(classes) * 1.9)
    )

    for classe_idx, nome_classe in enumerate(classes):
        indices_classe = np.where(targets == classe_idx)[0]
        escolhidos = rng.choice(indices_classe, size=n_por_classe, replace=False)

        for col, img_idx in enumerate(escolhidos):
            img, _ = dataset[int(img_idx)]
            ax = axes[classe_idx, col]
            ax.imshow(img)
            ax.axis("off")
            if col == 0:
                ax.set_title(nome_classe, fontsize=9, loc="left", fontweight="bold")

    plt.suptitle("Amostras do Dataset EuroSAT (RGB 64x64) — 5 por Classe", fontsize=13)
    plt.tight_layout()
    if caminho_saida is not None:
        plt.savefig(caminho_saida, dpi=150)
    plt.show()


def calcular_media_desvio_treino(
    dataset_base: datasets.EuroSAT,
    idx_train: np.ndarray,
    batch_size: int = BATCH_SIZE,
) -> tuple[list[float], list[float]]:
    """
    Calcula média e desvio-padrão de cada canal (R, G, B) no intervalo [0, 1]
    utilizando APENAS as imagens do conjunto de treino (evita data leakage).
    """
    ds_stats = SubsetComTransform(
        dataset_base, idx_train, transform=transforms.ToTensor()
    )
    loader_stats = DataLoader(ds_stats, batch_size=batch_size, shuffle=False)

    soma = torch.zeros(3, dtype=torch.float64)
    soma_quad = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0

    for xb, _ in loader_stats:
        xb64 = xb.to(torch.float64)
        b, _, h, w = xb64.shape
        soma += xb64.sum(dim=[0, 2, 3])
        soma_quad += (xb64 ** 2).sum(dim=[0, 2, 3])
        total_pixels += b * h * w

    media = soma / total_pixels
    variancia = torch.clamp(soma_quad / total_pixels - media ** 2, min=1e-12)
    desvio = torch.sqrt(variancia)

    return media.to(torch.float32).tolist(), desvio.to(torch.float32).tolist()


def criar_dataloaders(
    dataset_base: datasets.EuroSAT,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    media: list[float],
    desvio: list[float],
    usar_augmentation: bool = False,
    batch_size: int = BATCH_SIZE,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Cria DataLoaders (batch=64) com embaralhamento apenas no treino."""
    transform_padrao = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=media, std=desvio),
        ]
    )

    if usar_augmentation:
        # Data augmentation aplicado APENAS ao conjunto de treino
        transform_treino = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90),
                transforms.ToTensor(),
                transforms.Normalize(mean=media, std=desvio),
            ]
        )
    else:
        transform_treino = transform_padrao

    ds_train = SubsetComTransform(dataset_base, idx_train, transform=transform_treino)
    ds_val = SubsetComTransform(dataset_base, idx_val, transform=transform_padrao)
    ds_test = SubsetComTransform(dataset_base, idx_test, transform=transform_padrao)

    gerador = torch.Generator().manual_seed(RANDOM_STATE)
    train_loader = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        generator=gerador,
    )
    val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

# TAREFA 2: TOPOLOGIA DA CNN

class EuroSATCNN(nn.Module):
    """
    CNN especificada no Problema 3:
    - Entrada RGB 3x64x64
    - Conv1 (32 filtros 3x3, stride=1, padding=1) + ReLU + MaxPool(2x2, stride=2) -> 32x32x32
    - Conv2 (64 filtros 3x3, stride=1, padding=1) + ReLU + MaxPool(2x2, stride=2) -> 64x16x16
    - Conv3 (128 filtros 3x3, stride=1, padding=1) + ReLU + MaxPool(2x2, stride=2) -> 128x8x8
    - Flatten (8192) -> FC(128) + ReLU -> FC(10) sem ativação (CrossEntropyLoss aplica softmax)
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.extrator = nn.Sequential(
            # Bloco convolucional 1
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Bloco convolucional 2
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Bloco convolucional 3
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classificador = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),  # Sem softmax (incorporada na CrossEntropyLoss)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.extrator(x)
        return self.classificador(x)


def avaliar_loader(
    modelo: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Calcula loss média, acurácia e retorna (y_true, y_pred) em um DataLoader."""
    modelo.eval()
    perda_total = 0.0
    corretos = 0
    total = 0
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = modelo(xb)
            loss = criterion(logits, yb)

            preds = logits.argmax(dim=1)
            perda_total += loss.item() * xb.size(0)
            corretos += int((preds == yb).sum().item())
            total += xb.size(0)

            y_true_list.append(yb.cpu().numpy())
            y_pred_list.append(preds.cpu().numpy())

    loss_media = perda_total / total
    acuracia = corretos / total
    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    return loss_media, acuracia, y_true, y_pred


def treinar_cnn(
    modelo: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    n_epochs: int = N_EPOCHS,
    lr: float = LEARNING_RATE,
    rotulo_experimento: str = "Sem Data Augmentation",
) -> dict:
    """
    Treina a CNN por 30 épocas com Adam e CrossEntropyLoss,
    registrando loss e acurácia de treino/validação e salvando
    os pesos da época com menor loss de validação (parada antecipada).
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(modelo.parameters(), lr=lr)

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []

    melhor_val_loss = float("inf")
    melhor_epoca = 1
    melhores_pesos = copy.deepcopy(modelo.state_dict())

    print(f"\n--- Treinamento: {rotulo_experimento} ({n_epochs} épocas) ---")
    for epoca in range(1, n_epochs + 1):
        modelo.train()
        perda_treino = 0.0
        corretos_treino = 0
        total_treino = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = modelo(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            perda_treino += loss.item() * xb.size(0)
            corretos_treino += int((preds == yb).sum().item())
            total_treino += xb.size(0)

        tr_loss = perda_treino / total_treino
        tr_acc = corretos_treino / total_treino
        va_loss, va_acc, _, _ = avaliar_loader(modelo, val_loader, criterion, device)

        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)

        marcador = ""
        if va_loss < melhor_val_loss:
            melhor_val_loss = va_loss
            melhor_epoca = epoca
            melhores_pesos = copy.deepcopy(modelo.state_dict())
            marcador = " *"

        print(
            f"Época {epoca:>2}/{n_epochs} | "
            f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.4f} | "
            f"Val Loss: {va_loss:.4f} | Val Acc: {va_acc:.4f}{marcador}"
        )

    # Restaura os pesos da época com menor loss de validação
    modelo.load_state_dict(melhores_pesos)

    return {
        "modelo": modelo,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "melhor_epoca": melhor_epoca,
        "melhor_val_loss": melhor_val_loss,
    }


def plotar_curvas_treinamento(
    historico: dict,
    titulo: str,
    caminho_saida: Path,
) -> None:
    """Plota curvas de loss e acurácia (treino vs validação) lado a lado."""
    epocas = range(1, len(historico["train_losses"]) + 1)
    melhor_ep = historico["melhor_epoca"]

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5))

    # Painel 1: Loss
    ax_loss.plot(epocas, historico["train_losses"], label="Treino", linewidth=2.0)
    ax_loss.plot(
        epocas, historico["val_losses"], label="Validação", linewidth=2.0, linestyle="--"
    )
    ax_loss.axvline(
        melhor_ep,
        color="crimson",
        linestyle=":",
        linewidth=1.6,
        label=f"Menor Val Loss (época {melhor_ep})",
    )
    ax_loss.set_title("Curva de Loss")
    ax_loss.set_xlabel("Épocas")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.legend()
    ax_loss.grid(True, linestyle="--", alpha=0.5)

    # Painel 2: Acurácia
    ax_acc.plot(epocas, historico["train_accs"], label="Treino", linewidth=2.0)
    ax_acc.plot(
        epocas, historico["val_accs"], label="Validação", linewidth=2.0, linestyle="--"
    )
    ax_acc.axvline(
        melhor_ep,
        color="crimson",
        linestyle=":",
        linewidth=1.6,
        label=f"Parada antecipada (época {melhor_ep})",
    )
    ax_acc.set_title("Curva de Acurácia")
    ax_acc.set_xlabel("Épocas")
    ax_acc.set_ylabel("Acurácia")
    ax_acc.legend()
    ax_acc.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(titulo, fontsize=13)
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=150)
    plt.show()


def identificar_pares_mais_confundidos(
    cm: np.ndarray, classes: list[str], top_k: int = 3
) -> list[dict]:
    """
    Identifica os top_k pares de classes mais confundidos entre si,
    somando os erros nos dois sentidos: (i -> j) + (j -> i).
    """
    pares = []
    n = len(classes)
    for i in range(n):
        for j in range(i + 1, n):
            i_para_j = int(cm[i, j])
            j_para_i = int(cm[j, i])
            total = i_para_j + j_para_i
            pares.append(
                {
                    "i": i,
                    "j": j,
                    "classe_i": classes[i],
                    "classe_j": classes[j],
                    "i_para_j": i_para_j,
                    "j_para_i": j_para_i,
                    "total": total,
                }
            )
    pares.sort(key=lambda item: item["total"], reverse=True)
    return pares[:top_k]


def plotar_erros_pares_confundidos(
    dataset_base: datasets.EuroSAT,
    idx_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pares_top3: list[dict],
    titulo: str,
    caminho_saida: Path,
    exemplos_por_par: int = 4,
) -> None:
    """
    Exibe exemplos reais de imagens classificadas incorretamente nos 3 pares
    mais confundidos, facilitando a discussão visual no relatório.
    """
    classes = dataset_base.classes
    fig, axes = plt.subplots(
        len(pares_top3),
        exemplos_por_par,
        figsize=(exemplos_por_par * 3.0, len(pares_top3) * 2.8),
    )

    for linha, par in enumerate(pares_top3):
        ci, cj = par["i"], par["j"]
        mascara = ((y_true == ci) & (y_pred == cj)) | ((y_true == cj) & (y_pred == ci))
        posicoes_erro = np.where(mascara)[0]

        for col in range(exemplos_por_par):
            ax = axes[linha, col]
            if col < len(posicoes_erro):
                pos = int(posicoes_erro[col])
                img_original, _ = dataset_base[int(idx_test[pos])]
                ax.imshow(img_original)
                ax.set_title(
                    f"Real: {classes[y_true[pos]]}\nPred: {classes[y_pred[pos]]}",
                    fontsize=8,
                )
            ax.axis("off")

    plt.suptitle(titulo, fontsize=12)
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=150)
    plt.show()


def avaliar_e_reportar_teste(
    modelo: nn.Module,
    test_loader: DataLoader,
    dataset_base: datasets.EuroSAT,
    idx_test: np.ndarray,
    device: torch.device,
    nome_modelo: str,
    sufixo_arquivo: str,
) -> dict:
    """Avalia no teste, gera matriz de confusão 10x10, métricas macro e top-3 pares."""
    criterion = nn.CrossEntropyLoss()
    classes = dataset_base.classes

    test_loss, _, y_true, y_pred = avaliar_loader(modelo, test_loader, criterion, device)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    acuracia = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    pares_top3 = identificar_pares_mais_confundidos(cm, classes, top_k=3)

    print(f"\n=== Avaliação no Conjunto de Teste — {nome_modelo} ===")
    print(f"Loss no Teste:        {test_loss:.4f}")
    print(f"Acurácia Global:      {acuracia:.4f} ({acuracia * 100:.2f}%)")
    print(f"Precisão Macro:       {prec_macro:.4f}")
    print(f"Recall Macro:         {rec_macro:.4f}")
    print(f"F1-score Macro:       {f1_macro:.4f}")
    print("\nRelatório de Classificação por Classe:")
    print(
        classification_report(
            y_true, y_pred, target_names=classes, digits=4, zero_division=0
        )
    )

    print("Três pares de classes mais confundidos entre si:")
    for rank, par in enumerate(pares_top3, start=1):
        print(
            f"  {rank}. {par['classe_i']} <-> {par['classe_j']}: "
            f"{par['total']} erros totais "
            f"({par['classe_i']} -> {par['classe_j']}: {par['i_para_j']} | "
            f"{par['classe_j']} -> {par['classe_i']}: {par['j_para_i']})"
        )

    # Plot da matriz de confusão 10x10
    fig_cm, ax_cm = plt.subplots(figsize=(9.5, 8.0))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(
        ax=ax_cm,
        cmap="Blues",
        colorbar=False,
        values_format="d",
        xticks_rotation=45,
    )
    ax_cm.set_title(f"Matriz de Confusão (10x10) — {nome_modelo}")
    plt.tight_layout()
    plt.savefig(BASE_DIR / f"matriz_confusao_{sufixo_arquivo}.png", dpi=150)
    plt.show()

    # Plot de exemplos classificados incorretamente nos 3 pares mais confundidos
    plotar_erros_pares_confundidos(
        dataset_base=dataset_base,
        idx_test=idx_test,
        y_true=y_true,
        y_pred=y_pred,
        pares_top3=pares_top3,
        titulo=f"Exemplos de Erros nos 3 Pares Mais Confundidos — {nome_modelo}",
        caminho_saida=BASE_DIR / f"erros_pares_{sufixo_arquivo}.png",
    )

    return {
        "test_loss": test_loss,
        "acuracia": acuracia,
        "prec_macro": prec_macro,
        "rec_macro": rec_macro,
        "f1_macro": f1_macro,
        "cm": cm,
        "pares_top3": pares_top3,
    }


def main() -> None:
    fixar_sementes(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo utilizado: {device}")

    # TAREFA 1: PREPARAÇÃO DOS DADOS

    dataset_base = carregar_eurosat(DATA_DIR)
    classes = dataset_base.classes
    targets = np.array(dataset_base.targets)
    indices = np.arange(len(dataset_base))

    print(f"\nTotal de imagens no EuroSAT RGB: {len(dataset_base)}")
    print("Quantidade de imagens por classe:")
    contagens = {}
    for idx_c, nome_c in enumerate(classes):
        qtd = int((targets == idx_c).sum())
        contagens[nome_c] = qtd
        print(f"  - {nome_c:<22}: {qtd} ({qtd / len(dataset_base) * 100:.2f}%)")

    qtd_min = min(contagens.values())
    qtd_max = max(contagens.values())
    print(
        f"Razão maior/menor classe: {qtd_max}/{qtd_min} = {qtd_max / qtd_min:.2f} "
        "(conjunto aproximadamente balanceado / leve desbalanceamento)."
    )

    # Grade com 5 imagens de cada classe
    exibir_grade_amostras(
        dataset_base,
        n_por_classe=5,
        caminho_saida=BASE_DIR / "grade_amostras_eurosat.png",
    )

    # Divisão estratificada: 70% treino, 15% validação, 15% teste
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices,
        targets,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=targets,
    )
    idx_val, idx_test, _, _ = train_test_split(
        idx_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    print(
        f"\nDivisão estratificada -> Treino: {len(idx_train)} (70%) | "
        f"Validação: {len(idx_val)} (15%) | Teste: {len(idx_test)} (15%)"
    )

    # Estatísticas Z-score por canal (R, G, B) calculadas APENAS sobre o treino
    media_rgb, desvio_rgb = calcular_media_desvio_treino(dataset_base, idx_train)
    print(f"Média RGB (treino):  {[round(m, 4) for m in media_rgb]}")
    print(f"Desvio RGB (treino): {[round(s, 4) for s in desvio_rgb]}")

    # TAREFAS 2, 3 E 4: CNN SEM DATA AUGMENTATION

    train_loader_base, val_loader, test_loader = criar_dataloaders(
        dataset_base,
        idx_train,
        idx_val,
        idx_test,
        media_rgb,
        desvio_rgb,
        usar_augmentation=False,
        batch_size=BATCH_SIZE,
    )

    fixar_sementes(RANDOM_STATE)
    modelo_sem_aug = EuroSATCNN(num_classes=NUM_CLASSES).to(device)
    total_params = sum(p.numel() for p in modelo_sem_aug.parameters())
    print(f"\nTotal de parâmetros treináveis da CNN: {total_params:,}")

    hist_sem_aug = treinar_cnn(
        modelo_sem_aug,
        train_loader_base,
        val_loader,
        device,
        n_epochs=N_EPOCHS,
        lr=LEARNING_RATE,
        rotulo_experimento="CNN Sem Data Augmentation",
    )

    plotar_curvas_treinamento(
        hist_sem_aug,
        titulo="Curvas de Treinamento — CNN Sem Data Augmentation",
        caminho_saida=BASE_DIR / "curvas_cnn_sem_augmentation.png",
    )

    res_sem_aug = avaliar_e_reportar_teste(
        modelo=hist_sem_aug["modelo"],
        test_loader=test_loader,
        dataset_base=dataset_base,
        idx_test=idx_test,
        device=device,
        nome_modelo="CNN Sem Data Augmentation",
        sufixo_arquivo="sem_aug",
    )
    # TAREFA 5: MESMA CNN COM DATA AUGMENTATION (APENAS NO TREINO)

    train_loader_aug, val_loader_aug, test_loader_aug = criar_dataloaders(
        dataset_base,
        idx_train,
        idx_val,
        idx_test,
        media_rgb,
        desvio_rgb,
        usar_augmentation=True,
        batch_size=BATCH_SIZE,
    )

    fixar_sementes(RANDOM_STATE)
    modelo_com_aug = EuroSATCNN(num_classes=NUM_CLASSES).to(device)

    hist_com_aug = treinar_cnn(
        modelo_com_aug,
        train_loader_aug,
        val_loader_aug,
        device,
        n_epochs=N_EPOCHS,
        lr=LEARNING_RATE,
        rotulo_experimento="CNN Com Data Augmentation",
    )

    plotar_curvas_treinamento(
        hist_com_aug,
        titulo="Curvas de Treinamento — CNN Com Data Augmentation",
        caminho_saida=BASE_DIR / "curvas_cnn_com_augmentation.png",
    )

    res_com_aug = avaliar_e_reportar_teste(
        modelo=hist_com_aug["modelo"],
        test_loader=test_loader_aug,
        dataset_base=dataset_base,
        idx_test=idx_test,
        device=device,
        nome_modelo="CNN Com Data Augmentation",
        sufixo_arquivo="com_aug",
    )

    # RESUMO COMPARATIVO FINAL - SEM vs. COM DATA AUGMENTATION
 
    ep_sem = hist_sem_aug["melhor_epoca"] - 1
    ep_com = hist_com_aug["melhor_epoca"] - 1

    gap_acc_final_sem = hist_sem_aug["train_accs"][-1] - hist_sem_aug["val_accs"][-1]
    gap_acc_final_com = hist_com_aug["train_accs"][-1] - hist_com_aug["val_accs"][-1]
    gap_loss_final_sem = hist_sem_aug["val_losses"][-1] - hist_sem_aug["train_losses"][-1]
    gap_loss_final_com = hist_com_aug["val_losses"][-1] - hist_com_aug["train_losses"][-1]

    print("\nCOMPARAÇÃO FINAL: SEM vs. COM AUGMENTATION")
    print(f"{'Métrica':<42} | {'Sem Aug':>12} | {'Com Aug':>12}")
    print("-" * 72)
    print(
        f"{'Época selecionada (parada antecipada)':<42} | "
        f"{hist_sem_aug['melhor_epoca']:>12d} | {hist_com_aug['melhor_epoca']:>12d}"
    )
    print(
        f"{'Menor Val Loss':<42} | "
        f"{hist_sem_aug['melhor_val_loss']:>12.4f} | {hist_com_aug['melhor_val_loss']:>12.4f}"
    )
    print(
        f"{'Gap Acc (Treino - Val) na época 30':<42} | "
        f"{gap_acc_final_sem:>12.4f} | {gap_acc_final_com:>12.4f}"
    )
    print(
        f"{'Gap Loss (Val - Treino) na época 30':<42} | "
        f"{gap_loss_final_sem:>12.4f} | {gap_loss_final_com:>12.4f}"
    )
    print(
        f"{'Gap Acc na época de parada':<42} | "
        f"{hist_sem_aug['train_accs'][ep_sem] - hist_sem_aug['val_accs'][ep_sem]:>12.4f} | "
        f"{hist_com_aug['train_accs'][ep_com] - hist_com_aug['val_accs'][ep_com]:>12.4f}"
    )
    print(
        f"{'Acurácia no Teste':<42} | "
        f"{res_sem_aug['acuracia']:>12.4f} | {res_com_aug['acuracia']:>12.4f}"
    )
    print(
        f"{'F1-score Macro no Teste':<42} | "
        f"{res_sem_aug['f1_macro']:>12.4f} | {res_com_aug['f1_macro']:>12.4f}"
    )

    print("\nDesempenho nos 3 pares mais confundidos (referência: modelo sem augmentation):")
    cm_sem = res_sem_aug["cm"]
    cm_com = res_com_aug["cm"]
    for par in res_sem_aug["pares_top3"]:
        i, j = par["i"], par["j"]
        erros_sem = int(cm_sem[i, j] + cm_sem[j, i])
        erros_com = int(cm_com[i, j] + cm_com[j, i])
        print(
            f"  - {par['classe_i']} <-> {par['classe_j']}: "
            f"Sem Aug = {erros_sem} erros | Com Aug = {erros_com} erros "
            f"(variação: {erros_com - erros_sem:+d})"
        )


if __name__ == "__main__":
    main()