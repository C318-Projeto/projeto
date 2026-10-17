"""Experimento reproduzível de classificação de risco de crédito."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, roc_auc_score,
)

from model import train_model
from terminal import FIELDS, section, show_results

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "SouthGermanCredit.asc"
RESULTS = ROOT / "results"


def load_data(path):
    df = pd.read_csv(path, sep=r"\s+")
    if "kredit" not in df or df.shape[1] != 21:
        raise ValueError("Esperadas 20 variáveis e a coluna kredit.")
    if df.isna().any().any() or set(df.kredit.unique()) != {0, 1}:
        raise ValueError("Verifique dados ausentes e os rótulos 0/1.")
    return df


def evaluate(model, X_test, y_test):
    predicted = model.predict(X_test)
    # A classe de interesse para risco é 0 (crédito ruim).
    bad_index = list(model.classes_).index(0)
    return {
        "accuracy": accuracy_score(y_test, predicted),
        "balanced_accuracy": balanced_accuracy_score(y_test, predicted),
        "roc_auc_bad_credit": roc_auc_score(
            (y_test == 0).astype(int), model.predict_proba(X_test)[:, bad_index],
        ),
        "classification_report": classification_report(
            y_test, predicted, labels=[0, 1], target_names=["Ruim", "Bom"],
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix_labels": ["Ruim", "Bom"],
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        "bad_classified_as_good": int(((y_test == 0) & (predicted == 1)).sum()),
    }


def create_plots(df, model, X_test, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    df.kredit.value_counts().reindex([0, 1]).plot.bar(ax=axes[0], color=["#bf5252", "#348c76"])
    axes[0].set(xticklabels=["Ruim", "Bom"], title="Distribuição das classes", ylabel="Registros", xlabel="Classe de crédito")
    axes[0].tick_params(axis="x", rotation=0)
    df["alter"].plot.hist(bins=20, ax=axes[1], title="Idade (anos)")
    df["laufzeit"].plot.hist(bins=15, ax=axes[2], title="Duração do crédito (meses)")
    for ax in axes[1:]:
        ax.set_ylabel("Frequência")
    fig.tight_layout()
    fig.savefig(RESULTS / "analise_exploratoria.png", dpi=150)
    plt.close(fig)
    ConfusionMatrixDisplay.from_predictions(
        y_test, model.predict(X_test), labels=[0, 1],
        display_labels=["Ruim", "Bom"], cmap="Blues", colorbar=False,
    )
    plt.xlabel("Classe prevista")
    plt.ylabel("Classe real")
    plt.tight_layout()
    plt.savefig(RESULTS / "matriz_confusao.png", dpi=150)
    plt.close()


def interactive_prediction(model, df):
    section("SIMULAÇÃO | PERFIL PARA CLASSIFICAÇÃO DE CRÉDITO")
    print("Escolha o número de uma opção ou informe o valor solicitado.")
    print("Enter mantém o exemplo sugerido entre colchetes.")
    print("Valores sugeridos são medianas da base, apenas para demonstração.")
    print("Valores monetários seguem a base histórica; não informe valores em reais.")
    print("Digite 'sair' a qualquer momento para encerrar a simulação.")
    values = {}
    for step, column in enumerate(df.drop(columns="kredit"), start=1):
        title, options = FIELDS[column]
        default = int(df[column].median())
        print(f"\n{step:02d}/20 | {title}")
        if options:
            for code, description in options.items():
                print(f"  {code:>2} - {description}")
            print(f"  Exemplo sugerido: {options[default]}")
        else:
            print("  Informe um número inteiro positivo.")
        while True:
            raw = input(f"  {'Opção' if options else 'Valor'} [{default}]: ").strip()
            if raw.lower() == "sair":
                print("\nSimulação encerrada.")
                return
            try:
                value = default if not raw else int(raw)
                if options and value not in options:
                    raise ValueError()
                if column in ("alter", "hoehe", "laufzeit") and value <= 0:
                    raise ValueError()
                values[column] = value
                break
            except ValueError:
                print("  Entrada inválida. Escolha uma das opções exibidas." if options
                      else "  Entrada inválida. Informe um número inteiro maior que zero.")
    section("RESUMO DO PERFIL INFORMADO")
    for column, value in values.items():
        title, options = FIELDS[column]
        print(f"{title}: {options[value] if options else value}")
    prediction = int(model.predict(pd.DataFrame([values]))[0])
    section("RESULTADO DA SIMULAÇÃO")
    print("Classificação prevista:", "BOM RISCO DE CRÉDITO" if prediction == 1 else "MAU RISCO DE CRÉDITO")
    print("Resultado acadêmico baseado em dados históricos; não é uma decisão de concessão.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser._positionals.title = "Argumentos posicionais"
    parser._optionals.title = "Opções"
    parser.add_argument("-h", "--help", action="help", help="Exibe esta ajuda e encerra")
    parser.add_argument("--data", "--dados", type=Path, default=DATA, metavar="ARQUIVO", help="Caminho da base de dados")
    parser.add_argument("--predict", "--simular", action="store_true", help="Inicia a simulação após o treinamento")
    args = parser.parse_args()
    section("ANÁLISE DE CRÉDITO | PROJETO C318")
    print("Classificação supervisionada com árvore de decisão")
    print("\nCarregando a base e treinando o modelo...")
    df = load_data(args.data)
    model, X_train, X_test, y_train, y_test = train_model(df)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    metrics = {
        "seed": 42, "train_rows": len(X_train), "test_rows": len(X_test),
        "decision_tree": evaluate(model, X_test, y_test),
        "baseline_majority": evaluate(baseline, X_test, y_test),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    summary = {
        "rows": len(df), "features": df.shape[1] - 1,
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {"bad": int((df.kredit == 0).sum()), "good": int((df.kredit == 1).sum())},
        "descriptive_statistics": df.describe().to_dict(),
    }
    (RESULTS / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    joblib.dump(model, RESULTS / "model.joblib")
    create_plots(df, model, X_test, y_test)
    print(f"\nBase: {len(df)} registros | Treino: {len(X_train)} | Teste: {len(X_test)}")
    print(f"Créditos bons: {summary['class_counts']['good']} | Créditos ruins: {summary['class_counts']['bad']}")
    show_results(metrics)
    section("ARQUIVOS GERADOS")
    print("Métricas, resumo dos dados, gráficos e modelo treinado.")
    print(f"Pasta: {RESULTS}")
    if args.predict:
        interactive_prediction(model, df)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nOperação encerrada.")
