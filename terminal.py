"""Textos e apresentação em português para o terminal."""

FIELDS = {
    "laufkont": ("Situação da conta corrente", {1: "Sem conta corrente", 2: "Saldo negativo", 3: "Saldo de 0 a menos de 200 DM", 4: "Saldo a partir de 200 DM / salário há pelo menos 1 ano"}),
    "laufzeit": ("Duração do crédito (meses)", None),
    "moral": ("Histórico de crédito", {0: "Atraso em pagamentos anteriores", 1: "Conta crítica / outros créditos em outra instituição", 2: "Sem créditos anteriores ou todos pagos", 3: "Créditos atuais pagos em dia", 4: "Todos os créditos neste banco pagos"}),
    "verw": ("Finalidade do crédito", {0: "Outros", 1: "Carro novo", 2: "Carro usado", 3: "Móveis e equipamentos", 4: "Rádio e televisão", 5: "Eletrodomésticos", 6: "Reformas", 7: "Educação", 8: "Férias", 9: "Requalificação profissional", 10: "Negócio"}),
    "hoehe": ("Valor do crédito (escala histórica da base)", None),
    "sparkont": ("Poupança", {1: "Desconhecida / sem poupança", 2: "Menos de 100 DM", 3: "De 100 a menos de 500 DM", 4: "De 500 a menos de 1.000 DM", 5: "A partir de 1.000 DM"}),
    "beszeit": ("Tempo no emprego atual", {1: "Desempregado", 2: "Menos de 1 ano", 3: "De 1 a menos de 4 anos", 4: "De 4 a menos de 7 anos", 5: "7 anos ou mais"}),
    "rate": ("Parcela em relação à renda disponível", {1: "35% ou mais", 2: "De 25% a menos de 35%", 3: "De 20% a menos de 25%", 4: "Menos de 20%"}),
    "famges": ("Sexo e estado civil (categoria combinada da base)", {1: "Homem divorciado ou separado", 2: "Mulher não solteira ou homem solteiro", 3: "Homem casado ou viúvo", 4: "Mulher solteira"}),
    "buerge": ("Outro solicitante ou fiador", {1: "Nenhum", 2: "Outro solicitante", 3: "Fiador"}),
    "wohnzeit": ("Tempo na residência atual", {1: "Menos de 1 ano", 2: "De 1 a menos de 4 anos", 3: "De 4 a menos de 7 anos", 4: "7 anos ou mais"}),
    "verm": ("Patrimônio de maior categoria", {1: "Desconhecido / sem patrimônio", 2: "Carro ou outros bens", 3: "Poupança habitacional / seguro de vida", 4: "Imóvel"}),
    "alter": ("Idade (anos)", None),
    "weitkred": ("Outros planos de pagamento parcelado", {1: "Em bancos", 2: "Em lojas", 3: "Nenhum"}),
    "wohn": ("Tipo de moradia", {1: "Gratuita ou cedida", 2: "Alugada", 3: "Própria"}),
    "bishkred": ("Quantidade de créditos neste banco (incluindo o atual)", {1: "Um", 2: "Dois ou três", 3: "Quatro ou cinco", 4: "Seis ou mais"}),
    "beruf": ("Categoria profissional", {1: "Desempregado / não qualificado não residente", 2: "Não qualificado residente", 3: "Trabalhador qualificado / funcionário", 4: "Gestor / autônomo / altamente qualificado"}),
    "pers": ("Pessoas financeiramente dependentes", {1: "Três ou mais", 2: "De zero a duas"}),
    "telef": ("Telefone fixo no nome do cliente", {1: "Não", 2: "Sim"}),
    "gastarb": ("Trabalhador estrangeiro", {1: "Sim", 2: "Não"}),
}


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def percent(value):
    return f"{value * 100:.1f}%".replace(".", ",")


def show_results(metrics):
    section("AVALIAÇÃO DO MODELO | DADOS DE TESTE")
    print(f"{'Modelo':<32} {'Acurácia':>12} {'Ac. balanceada':>18}")
    print("-" * 72)
    for key, label in [("decision_tree", "Árvore de decisão"), ("baseline_majority", "Referência: classe mais frequente")]:
        result = metrics[key]
        print(f"{label:<32} {percent(result['accuracy']):>12} {percent(result['balanced_accuracy']):>18}")
    result = metrics["decision_tree"]
    print("\nDesempenho por classe da árvore de decisão:")
    print(f"{'Classe':<14} {'Precisão':>12} {'Sensibilidade':>16} {'Medida F1':>12} {'Exemplos':>10}")
    for label in ["Ruim", "Bom"]:
        row = result["classification_report"][label]
        print(f"{label:<14} {percent(row['precision']):>12} {percent(row['recall']):>16} {percent(row['f1-score']):>12} {int(row['support']):>10}")
    print("\nSensibilidade: proporção dos exemplos reais da classe identificados.")
    print(f"AUC-ROC para crédito ruim: {result['roc_auc_bad_credit']:.3f}".replace(".", ","))
    print("\nMatriz de confusão (linhas = real; colunas = previsto):")
    print(f"{'':14} {'Previsto ruim':>16} {'Previsto bom':>16}")
    for label, row in zip(["Real ruim", "Real bom"], result["confusion_matrix"]):
        print(f"{label:<14} {row[0]:>16} {row[1]:>16}")
    print(f"\nCréditos ruins classificados como bons: {result['bad_classified_as_good']}")
