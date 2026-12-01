import copy
import random
from collections.abc import Sized
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch  # pyright: ignore[reportMissingImports]
import torch.nn as nn  # pyright: ignore[reportMissingImports]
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset  # pyright: ignore[reportMissingImports]


# CONFIGURAÇÕES GLOBAIS E REPRODUTIBILIDADE

RANDOM_STATE = 42
BATCH_SIZE = 256
N_EPOCHS = 50
LEARNING_RATE = 1e-3
DECISION_THRESHOLD = 0.5

# Pasta onde este script está salvo (facilita localizar os .txt e salvar os .png)
BASE_DIR = Path(__file__).resolve().parent

COL_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "attack_type", "difficulty_level",
]

CAT_COLS = ["protocol_type", "service", "flag"]
NUM_COLS = [col for col in COL_NAMES[:-2] if col not in CAT_COLS]


def fixar_sementes(seed: int = RANDOM_STATE) -> None:
    """Garante reprodutibilidade entre execuções no Python, NumPy e PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def localizar_arquivo(nome_arquivo: str) -> Path:
    """Procura o arquivo na pasta do script ou na pasta atual de execução."""
    candidatos = [
        BASE_DIR / nome_arquivo,
        BASE_DIR / "data" / nome_arquivo,
        BASE_DIR / "archive" / nome_arquivo,
        BASE_DIR / "archive" / "nsl-kdd" / nome_arquivo,
        Path(nome_arquivo),
    ]
    for caminho in candidatos:
        if caminho.exists():
            return caminho
    raise FileNotFoundError(
        f"Arquivo '{nome_arquivo}' não encontrado. "
        f"Baixe o dataset NSL-KDD no Kaggle e coloque '{nome_arquivo}' em:\n{BASE_DIR}"
    )


def carregar_dados() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega KDDTrain+.txt e KDDTest+.txt atribuindo os rótulos de colunas."""
    caminho_treino = localizar_arquivo("KDDTrain+.txt")
    caminho_teste = localizar_arquivo("KDDTest+.txt")

    df_train = pd.read_csv(caminho_treino, header=None, names=COL_NAMES)
    df_test = pd.read_csv(caminho_teste, header=None, names=COL_NAMES)
    return df_train, df_test


def preparar_dados(
    df_train: pd.DataFrame, df_test: pd.DataFrame
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """
    Executa a Tarefa 1:
    - Remove 'difficulty_level';
    - Binariza o rótulo (normal -> 0, qualquer ataque -> 1);
    - Aplica one-hot encoding nos 3 atributos categóricos;
    - Reserva 20% do conjunto de treino para validação;
    - Aplica Z-score nos 38 atributos numéricos usando APENAS as estatísticas do treino.
    """
    df_train = df_train.drop(columns=["difficulty_level"]).copy()
    df_test = df_test.drop(columns=["difficulty_level"]).copy()

    # Rótulos binários: 0 para normal, 1 para qualquer ataque
    y_train_full = (
        (df_train["attack_type"].astype(str).str.strip() != "normal")
        .astype(np.float32)
        .to_numpy()
    )
    y_test = (
        (df_test["attack_type"].astype(str).str.strip() != "normal")
        .astype(np.float32)
        .to_numpy()
    )

    X_train_full_df = df_train.drop(columns=["attack_type"])
    X_test_df = df_test.drop(columns=["attack_type"])

    # One-hot encoding nos atributos categóricos (protocol_type, service, flag)
    X_train_full_df = pd.get_dummies(
        X_train_full_df, columns=CAT_COLS, dtype=np.float32
    )
    X_test_df = pd.get_dummies(
        X_test_df, columns=CAT_COLS, dtype=np.float32
    )

    # Garante exatamente as mesmas colunas no teste (categorias inéditas são ignoradas
    # e categorias ausentes no teste recebem 0.0)
    X_test_df = X_test_df.reindex(
        columns=X_train_full_df.columns, fill_value=0.0
    )

    # Divisão 80% treino / 20% validação 
    X_train_df, X_val_df, y_train, y_val = train_test_split(
        X_train_full_df,
        y_train_full,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )

    X_train_df = X_train_df.copy()
    X_val_df = X_val_df.copy()
    X_test_df = X_test_df.copy()

    # Normalização Z-score nos atributos numéricos ajustada APENAS no treino (evita data leakage)
    scaler = StandardScaler()
    X_train_df[NUM_COLS] = scaler.fit_transform(X_train_df[NUM_COLS])
    X_val_df[NUM_COLS] = scaler.transform(X_val_df[NUM_COLS])
    X_test_df[NUM_COLS] = scaler.transform(X_test_df[NUM_COLS])

    X_train = X_train_df.to_numpy(dtype=np.float32)
    X_val = X_val_df.to_numpy(dtype=np.float32)
    X_test = X_test_df.to_numpy(dtype=np.float32)

    return X_train, y_train, X_val, y_val, X_test, y_test


def criar_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = BATCH_SIZE,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Encapsula os arrays em TensorDataset e cria DataLoaders com mini-batches de 256."""
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32).unsqueeze(1),
    )
    test_ds = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32).unsqueeze(1),
    )

    # shuffle=True apenas no treino; validação e teste SEM embaralhamento após a divisão
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader



# TAREFA 2: IMPLEMENTAÇÃO DA MLP EM PYTORCH

class MLP(nn.Module):
    """
    Rede Perceptron Multicamadas (MLP) para classificação binária.
    A camada de saída NÃO possui função de ativação (retorna logits),
    pois a perda utilizada é nn.BCEWithLogitsLoss().
    """

    def __init__(
        self,
        input_dim: int,
        hidden_layers: list[int],
        activation: str = "relu",
    ) -> None:
        super().__init__()

        ativacoes = {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid,
        }
        if activation.lower() not in ativacoes:
            raise ValueError(f"Ativação não suportada: {activation}")

        act_cls = ativacoes[activation.lower()]
        camadas: list[nn.Module] = []
        dim_anterior = input_dim

        for num_neuronios in hidden_layers:
            camadas.append(nn.Linear(dim_anterior, num_neuronios))
            camadas.append(act_cls())
            dim_anterior = num_neuronios

        # Neurônio de saída sem função de ativação (BCEWithLogitsLoss aplica sigmoide)
        camadas.append(nn.Linear(dim_anterior, 1))
        self.rede = nn.Sequential(*camadas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rede(x)


def avaliar_loss_e_predicoes(
    modelo: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    limiar: float = DECISION_THRESHOLD,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Calcula a loss média e retorna (y_true, y_pred) aplicando sigmoide + limiar."""
    modelo.eval()
    perda_total = 0.0
    y_true_list: list[np.ndarray] = []
    y_prob_list: list[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = modelo(xb)
            loss = criterion(logits, yb)
            perda_total += loss.item() * xb.size(0)

            probs = torch.sigmoid(logits)
            y_true_list.append(yb.cpu().numpy())
            y_prob_list.append(probs.cpu().numpy())

    loss_media = perda_total / len(cast(Sized, loader.dataset))
    y_true = np.vstack(y_true_list).ravel().astype(int)
    y_prob = np.vstack(y_prob_list).ravel()
    y_pred = (y_prob >= limiar).astype(int)
    return loss_media, y_true, y_pred


def treinar_modelo(
    modelo: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    n_epochs: int = N_EPOCHS,
    lr: float = LEARNING_RATE,
) -> dict:
    """
    Treina a MLP por 50 épocas com Adam e BCEWithLogitsLoss,
    registrando loss de treino e validação a cada época e guardando
    os pesos do melhor ponto de parada antecipada (menor loss de validação).
    """
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(modelo.parameters(), lr=lr)

    train_losses: list[float] = []
    val_losses: list[float] = []

    melhor_val_loss = float("inf")
    melhor_epoca = 1
    melhores_pesos = copy.deepcopy(modelo.state_dict())

    for epoca in range(1, n_epochs + 1):
        modelo.train()
        perda_treino = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = modelo(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            perda_treino += loss.item() * xb.size(0)

        train_loss = perda_treino / len(cast(Sized, train_loader.dataset))
        val_loss, _, _ = avaliar_loss_e_predicoes(
            modelo, val_loader, criterion, device
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Monitoramento para parada antecipada (checkpoint dos melhores pesos)
        if val_loss < melhor_val_loss:
            melhor_val_loss = val_loss
            melhor_epoca = epoca
            melhores_pesos = copy.deepcopy(modelo.state_dict())

    # Restaura os pesos da época com menor loss de validação
    modelo.load_state_dict(melhores_pesos)
    _, y_val_true, y_val_pred = avaliar_loss_e_predicoes(
        modelo, val_loader, criterion, device
    )
    val_f1 = f1_score(y_val_true, y_val_pred)
    val_acc = accuracy_score(y_val_true, y_val_pred)

    return {
        "modelo": modelo,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "melhor_val_loss": melhor_val_loss,
        "melhor_epoca": melhor_epoca,
        "val_acc": val_acc,
        "val_f1": val_f1,
    }


def main() -> None:
    fixar_sementes(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo utilizado: {device}")

    # TAREFA 1: PREPARAÇÃO DOS DADOS
    
    df_train_raw, df_test_raw = carregar_dados()
    print(f"KDDTrain+ carregado: {df_train_raw.shape}")
    print(f"KDDTest+  carregado: {df_test_raw.shape}")

    X_train, y_train, X_val, y_val, X_test, y_test = preparar_dados(
        df_train_raw, df_test_raw
    )

    print(f"\nAtributos após one-hot encoding: {X_train.shape[1]}")
    print(
        f"Treino (80%):    {len(y_train)} amostras | "
        f"Normal (0): {(y_train == 0).sum()} | Ataque (1): {(y_train == 1).sum()}"
    )
    print(
        f"Validação (20%): {len(y_val)} amostras | "
        f"Normal (0): {(y_val == 0).sum()} | Ataque (1): {(y_val == 1).sum()}"
    )
    print(
        f"Teste (KDDTest): {len(y_test)} amostras | "
        f"Normal (0): {(y_test == 0).sum()} | Ataque (1): {(y_test == 1).sum()}"
    )

    train_loader, val_loader, test_loader = criar_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size=BATCH_SIZE
    )
    
    # TAREFA 3: ESTUDO DE TOPOLOGIAS, TREINAMENTO (50 ÉPOCAS) E VALIDAÇÃO
  
    input_dim = X_train.shape[1]

    # Topologias candidatas para comparação na validação
    topologias = [
        {"nome": "MLP [64] (ReLU)", "hidden": [64], "act": "relu"},
        {"nome": "MLP [64, 32] (ReLU)", "hidden": [64, 32], "act": "relu"},
        {"nome": "MLP [128, 64] (ReLU)", "hidden": [128, 64], "act": "relu"},
        {"nome": "MLP [128, 64] (Tanh)", "hidden": [128, 64], "act": "tanh"},
        {"nome": "MLP [128, 64, 32] (ReLU)", "hidden": [128, 64, 32], "act": "relu"},
    ]

    resultados: list[dict] = []
    print(f"\n--- Comparação de Topologias ({N_EPOCHS} épocas, batch={BATCH_SIZE}) ---")
    for cfg in topologias:
        fixar_sementes(RANDOM_STATE)
        modelo = MLP(
            input_dim=input_dim,
            hidden_layers=cfg["hidden"],
            activation=cfg["act"],
        ).to(device)

        res = treinar_modelo(
            modelo, train_loader, val_loader, device, n_epochs=N_EPOCHS, lr=LEARNING_RATE
        )
        res["nome"] = cfg["nome"]
        resultados.append(res)

        print(
            f"{cfg['nome']:<26} | Melhor época (parada): {res['melhor_epoca']:>2} | "
            f"Menor Val Loss: {res['melhor_val_loss']:.5f} | "
            f"Val Acc: {res['val_acc']:.4f} | Val F1: {res['val_f1']:.4f}"
        )

    # Seleciona a arquitetura com menor loss de validação
    melhor = min(resultados, key=lambda r: r["melhor_val_loss"])
    print(
        f"\nMelhor topologia na validação: {melhor['nome']} "
        f"(menor Val Loss = {melhor['melhor_val_loss']:.5f} na época {melhor['melhor_epoca']})"
    )

    # Plot 1: Curvas de Loss (treino vs validação) de todas as topologias
    fig_all, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes_flat = axes.flatten()
    epocas = range(1, N_EPOCHS + 1)

    for idx, res in enumerate(resultados):
        ax = axes_flat[idx]
        ax.plot(epocas, res["train_losses"], label="Treino", linewidth=1.8)
        ax.plot(epocas, res["val_losses"], label="Validação", linewidth=1.8, linestyle="--")
        ax.axvline(
            res["melhor_epoca"],
            color="crimson",
            linestyle=":",
            linewidth=1.4,
            label=f"Parada ($N={res['melhor_epoca']}$)",
        )
        ax.set_title(res["nome"])
        ax.set_xlabel("Épocas")
        ax.set_ylabel("BCE Loss")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)

    axes_flat[5].axis("off")
    plt.suptitle("Comparação das Curvas de Loss por Topologia — MLP (NSL-KDD)", fontsize=13)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "comparacao_topologias_mlp.png", dpi=150)
    plt.show()

    # Plot 2: Curva detalhada de Treino vs Validação da melhor arquitetura
    fig_best, ax_best = plt.subplots(figsize=(8, 5))
    ax_best.plot(epocas, melhor["train_losses"], label="Loss de Treino", linewidth=2.0)
    ax_best.plot(
        epocas, melhor["val_losses"], label="Loss de Validação", linewidth=2.0, linestyle="--"
    )
    ax_best.axvline(
        melhor["melhor_epoca"],
        color="crimson",
        linestyle=":",
        linewidth=1.8,
        label=f"Ponto ótimo de parada antecipada (época {melhor['melhor_epoca']})",
    )
    ax_best.set_title(f"Curva de Aprendizagem — {melhor['nome']}")
    ax_best.set_xlabel("Épocas")
    ax_best.set_ylabel("BCEWithLogitsLoss")
    ax_best.legend()
    ax_best.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "curva_loss_melhor_mlp.png", dpi=150)
    plt.show()

    # TAREFA 4: AVALIAÇÃO FINAL NO CONJUNTO DE TESTE (KDDTest+.txt)

    criterion = nn.BCEWithLogitsLoss()
    test_loss, y_test_true, y_test_pred = avaliar_loss_e_predicoes(
        melhor["modelo"],
        test_loader,
        criterion,
        device,
        limiar=DECISION_THRESHOLD,
    )

    cm = confusion_matrix(y_test_true, y_test_pred, labels=[0, 1])
    acuracia = accuracy_score(y_test_true, y_test_pred)
    precisao = precision_score(y_test_true, y_test_pred, pos_label=1)
    recall = recall_score(y_test_true, y_test_pred, pos_label=1)
    f1 = f1_score(y_test_true, y_test_pred, pos_label=1)

    print("\n--- Avaliação Final no Conjunto de Teste (KDDTest+.txt) ---")
    print(f"Arquitetura avaliada: {melhor['nome']} (pesos da época {melhor['melhor_epoca']})")
    print(f"Loss no Teste:        {test_loss:.5f}")
    print("Matriz de Confusão (linhas = real, colunas = predito | [0 Normal, 1 Ataque]):")
    print(cm)
    print(f"\nAcurácia Global:         {acuracia:.4f} ({acuracia * 100:.2f}%)")
    print(f"Precisão (Ataque = 1):   {precisao:.4f}")
    print(f"Recall   (Ataque = 1):   {recall:.4f}")
    print(f"F1-score (Ataque = 1):   {f1:.4f}")
    print("\nRelatório de Classificação Completo:")
    print(
        classification_report(
            y_test_true,
            y_test_pred,
            labels=[0, 1],
            target_names=["Normal (0)", "Ataque (1)"],
            digits=4,
        )
    )

    # Plot da matriz de confusão
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Normal (0)", "Ataque (1)"]
    )
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
    disp.plot(ax=ax_cm, cmap="Blues", colorbar=False, values_format="d")
    ax_cm.set_title(f"Matriz de Confusão — {melhor['nome']} (Teste)")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "matriz_confusao_mlp.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()