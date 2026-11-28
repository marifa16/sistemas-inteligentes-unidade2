import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDRegressor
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

RandomState = 42 # reproducibilidade fixa

def carregar_dados() -> pd.DataFrame:
    """ Carrega os datasets Ionosphere localmente ou diratamente do repositório do UCI Machine Learning Repository. """
    arquivo_local = Path("inosphere.data")
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "ionosphere/ionosphere.data")
    fonte = arquivo_local if arquivo_local.exists() else url
    df = pd.read_csv(fonte, header=None)
    return df

def calcular_eqm(y_true: np.ndarray, u_pred: np.ndarray) -> float:
    """ Calcula a função de custo EQM (Erro Quadrático Médio) entre os valores reais e os valores previstos. """
    return float(0.5 * np.mean((y_true - u_pred) ** 2))

def treinar_etapas (X_train: np.ndarray,
    y_train: np.ndarray,
    eta: float,
    n_epochs: int = 200,
    random_state: int = RANDOM_STATE,
    limite_divergencia: float = 1e6,
    ) -> tuple[SGDRegressor, list[float], bool]:
    
    """ Treina o modelo Adaline usando o método de descida do gradiente estocástico (SGD) e retorna o modelo treinado, os valores de EQM por época e um indicador de divergência. """
                    
    modelo = SGDRegressor(loss='squared_loss',
        penalty=None,
        learning_rate='constant',
        eta0=eta,
        shuffle=True,
        random_state=random_state,
        )
                
    rng = np.random.default_rng(random_state)
    historic_eqm: list[float] = []
    divergiu = False
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_epochs):
            indices = rng.permutation(len(X_train))
            try:
                modelo.partial_fit(X_train[indices], y_train[indices])
                u_train = modelo.predict(X_train)
                eqm = calcular_eqm(y_train, u_train)
                
                if not np.isfinite(eqm) or eqm > limite_divergencia:
                    divergiu = True
                    break
                historic_eqm.append(eqm)
            except (ValueError, FloatingPointError):
                divergiu = True
                break
    return modelo, historic_eqm, divergiu


def classificar_sinal(modelo: SGDRegressor, X: np.ndarray) -> np.ndarray:
    """ Classifica os sinais usando o modelo Adaline treinado. """
    u_pred = modelo.predict(X)
    return np.where(u_pred >= 0.0, 1, -1)

#Tarefa 1: Preparar os dados

def main() -> None: 
    df = carregar_dados()
    print(f"Dataset carregado com formato original: {df.shape}")
    
    #Separa atributos e rótulos
    X_df = df.iloc[:, :-1].copy()
    y_df = df.iloc[:, -1].copy()
    
    #Converte rótulos para -1 e 1
    y_raw = y_df.map({'g': 1, 'b': -1})
    y = y_raw.map({'g': 1, 'b': -1}).to_numpy()
    print(
        f"Distribuição das classes: Boa: {np.sum(y == 1).sum()}, Ruim: {np.sum(y == -1).sum()}"
    )
    
    #Verifica se há valores ausentes
    ausentes = int(X_df.isnull().sum().sum())
    print(f"Valores ausentes: {ausentes}")
    if ausentes > 0:
        X_df = X_df.dropna()
        y = y[X_df.index]
        
    #Verifica e remove atributos constantes
    col_constantes = [col for col in X_df.columns if X_df[col].nunique() <= 1]
    print(f"Atributos constantes removidos: {col_constantes}")
    X_df = X_df.drop(columns=col_constantes)
    print(f"Formato da matriz de atributos após remoção de constantes: {X_df.shape}")
    
    #80% para treino e 20% para teste
    X_train, X_test, y_train, y_test = train_test_split(
        X_df.to_numpy(dtype=float),
        y,
        test_size=0.20,
        random_state=RandomState,
        stratify=y,)
    
    #Padronização Z-score
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    
    #Verifica do número de condicionamento antes e após a padronização
    X_aug_raw = np.column_stack([-np.ones(len(X_train_raw)), X_train_raw])
    X_aug_scaled = np.column_stack([-np.ones(len(X_train)), X_train])
    R_raw = (X_aug_raw.T @ X_aug_raw) / len(X_train_raw)
    R_norm = (X_aug_scaled.T @ X_aug_scaled) / len(X_train)
    print(f"Número de condicionamento antes da padronização: {np.linalg.cond(R_raw):.2f}")
    print(f"Número de condicionamento após a padronização: {np.linalg.cond(R_norm):.2f}")
    
    #Tarefa 2: Estudo da taxa de aprendizado (eta) com N = 200 épocas
    
    taxa_apred = [1e-4, 1e-3, 1e-2, 5e-2, 1e-1]
    n_epochs = 200
    resultados = []
    
    print("\nEstudo da taxa de aprendizado (eta) com N = 200 épocas")
    for eta in taxa_apred:
        modelo, perdas, divergiu = treinar_etapas(X_train, y_train, eta, n_epochs)
        resultados[eta] = {
            "modelo": modelo,
            "perdas": perdas,
            "divergiu": divergiu,
        }
        if divergiu:
            print(f"Eta = {eta:<6g} | Divergência detectada na época {len(perdas) + 1}.")
        else:
            print(f"Eta = {eta:<6g} | EQM inicial = {perdas[0]:.6f} | EQM final = {perdas[-1]:.6f} após {len(perdas)} épocas.")
    
    #Plotando as curvas de convergência
    fig, axes = plt.subplots(2, 3,figsize=(15, 8))
    axes_flat = axes.flatten()
    
    for idx, eta in enumerate(taxa_apred):
        ax = axes_flat[idx]
        infon = resultados[eta]
        perdas = infon["perdas"]
        
        if len(perdas) > 0:
            ax.plot(range(1, len(perdas) + 1), perdas, linewidth=1.8)
            status = "Divergiu" if infon["divergiu"] else "Convergiu"
            ax.set_title(f"Eta = {eta:<6g} | {status}")
        else:
            ax.text(0.5,
                    0.5,
                    "Divergência imediata",
                    ha='center',
                    va='center',
                    fontsize=10,
                    color='crimson'
                    transform=ax.transAxes,
            )
            ax.set_title(f"Eta = {eta:<6g} | Divergência imediata")
        
        ax.set_xlabel("Época")
        ax.set_ylabel("EQM")
        ax.grid(True, '--', linewidth=0.5)
        
        #Comparação das taxas que foram convergentes
        ax_comp = axes_flat[-5]
        for eta in taxa_apred:
            info = resultados[eta]
            if not info["divergiu"]:
                ax_comp.plot(range(1, len(info["perdas"]) + 1),
                            info["perdas"],
                            label=f"$\\eta = {eta:g}$",
                            linewidth=1.8
                            )
        ax_comp.set_title("Comparação das taxas de aprendizado convergentes")
        ax_comp.set_xlabel("Época")
        ax_comp.set_ylabel("EQM")
        ax_comp.legend()
        ax_comp.grid(True, '--', linewidth=0.5)
        
        plt.suptitle("Convergência da Função de Perda - Redes Adaline", fontsize=13)
        plt.tight_layout()
        plt.savefig("convergencia_adaline.png", dpi=150)
        plt.show()
        
        #escolhe o melhor eta com base no menor EQM final
        convergentes = {
            eta: info for eta, info in resultados.items() if not info["divergiu"]
        }
        melhor_eta = min(convergentes, key=lambda eta: convergentes[eta]["perdas"][-1])
        melhor_modelo = convergentes[melhor_eta]["modelo"]
        print(f"\nMelhor taxa de aprendizado: {melhor_eta} com EQM final = {convergentes[melhor_eta]['perdas'][-1]:.6f}")
        
#Tarefa 3: Avaliação do conjunto de teste 

    y_pred = classificar_sinal(melhor_modelo, X_test)
    
    #Matriz de confusão e métricas de avaliação
    
    cm = confusion_matrix(y_test, y_pred, labels=[1, -1])
    acuracia_boa = accuracy_score(y_test, y_pred)
    precisao_boa = precision_score(y_test, y_pred, pos_label=1)
    revocacao_boa = recall_score(y_test, y_pred, pos_label=1)
    f1_boa = f1_score(y_test, y_pred, pos_label=1)
    
    precisao_ruim = precision_score(y_test, y_pred, pos_label=-1)
    revocacao_ruim = recall_score(y_test, y_pred, pos_label=-1)
    f1_ruim = f1_score(y_test, y_pred, pos_label=-1)
    
    print("\nResultados no conjunto de teste:")
    print("Matriz de Confusão:")
    print(cm)
    print(f"Acurácia: {acuracia_boa:.4f} ({acuracia_boa * 100:.2f}%)")
    print(f"Precisão (Boa): {precisao_boa:.4f} | Revocação (Boa): {revocacao_boa:.4f} | F1-Score (Boa): {f1_boa:.4f}")
    print(f"Precisão (Ruim): {precisao_ruim:.4f} | Revocação (Ruim): {revocacao_ruim:.4f} | F1-Score (Ruim): {f1_ruim:.4f}")
    print("\nRelatório de Classificação:")
    print(classification_report(y_test, y_pred, target_names=["Ruim", "Boa"]))
    
    #Plotando a matriz de confusão
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                  display_labels=["Boa", "Ruim"])
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
    disp.plot(ax=ax_cm, cmap=plt.cm.Blues, colorbar=False)
    ax_cm.set_title("Matriz de Confusão - Conjunto de Teste ($\\eta = {melhor_eta:g}$)")
    plt.tight_layout()
    plt.savefig("matriz_confusao_adaline.png", dpi=150)
    plt.show()
    
    if __name__ == "__main__":
        main()