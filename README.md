# Classificação de risco de crédito

Projeto computacional da disciplina **C318 - Fundamentos de Machine Learning**

| Integrante | Nome | Curso | Matrícula |
|---|---|---|---|
| 1 | Felipe Santos de Souza | GES | 222 |
| 2 | João Marcos Cassemiro Delfino | GES | 288 |
| 3 | Pedro Vilas Boas Vasconcelos | GES | 437 |
| 4 | Thomas Victor Dias Carvalho | GES | 438 |


## Problema de negócio

Como identificar clientes de maior risco a partir de dados históricos e apoiar a análise de pedidos de crédito? O erro de classificar um crédito ruim como bom merece atenção, pois pode representar perda para a instituição.

## Objetivos e perguntas de negócio

**Objetivo de negócio:** investigar como dados históricos podem apoiar a identificação de pedidos com maior risco de descumprimento do pagamento. O estudo prioriza a análise dos erros que classificam créditos ruins como bons, sem ignorar a recusa incorreta de bons clientes.

**Objetivo de ciência de dados:** construir e avaliar uma pipeline reproduzível de classificação binária com árvore de decisão e comparar seu desempenho com uma referência simples.

Perguntas que orientam o projeto:

1. A árvore identifica créditos ruins melhor que prever sempre a classe mais frequente?
2. Quantos créditos ruins são classificados como bons e quantos bons são classificados como ruins?
3. Qual é o equilíbrio entre a identificação dos maus riscos e os erros sobre os bons riscos?
4. Como a distribuição das classes e as limitações históricas da base afetam a interpretação dos resultados?

A investigação de quais variáveis têm maior contribuição preditiva é uma possível extensão. A versão atual não calcula importância de variáveis nem estabelece relações de causa e efeito.

## Pesquisa e enquadramento do problema

O problema se enquadra em **aprendizagem supervisionada - classificação**, pois cada registro possui características de um crédito e um rótulo conhecido: `kredit = 0` (ruim) ou `kredit = 1` (bom). O modelo aprende com exemplos rotulados e é avaliado em registros separados do treinamento.

O contexto e a interpretação dos atributos foram pesquisados na documentação da South German Credit e no dicionário original incluído no repositório. A UCI apresenta essa versão como uma correção da documentação/codificação da base Statlog German Credit. Para evitar misturas de versões, este projeto usa os códigos do arquivo SouthGermanCredit e de seu próprio dicionário.

## Execução no Windows / PowerShell

Requer Python 3.10 ou superior. Na pasta do projeto:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Para digitar um exemplo após o treinamento:

```powershell
python main.py --predict
```

Também é possível usar `--simular`. O terminal exibe nomes e opções em português,
um resumo do perfil e a classificação final. Digite `sair` para interromper o
preenchimento. As opções seguem os códigos originais do dicionário da base.

## Dados e origem

### Coleta e disponibilidade

- **South German Credit**, UCI: https://archive.ics.uci.edu/dataset/573/south+german+credit
- DOI: https://doi.org/10.24432/C5QG88
- Licença: Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/).
- Arquivo original `SouthGermanCredit.asc`: 1.000 registros, 20 variáveis e o alvo `kredit`; 0 = ruim (300), 1 = bom (700).
- `data/codetable.txt` conserva o dicionário original de códigos, em inglês.
- Dados históricos de 1973 a 1975; os créditos ruins foram sobreamostrados. A distribuição não representa necessariamente a população nem o contexto atual.
- Valores de crédito estão em marcos alemães e sofreram transformação; não devem ser interpretados como valores monetários atuais.

Citação: South German Credit [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5QG88.

### Variáveis disponíveis

| Campo original | Informação |
|---|---|
| `laufkont` | Situação da conta corrente |
| `laufzeit` | Duração do crédito em meses |
| `moral` | Histórico de crédito |
| `verw` | Finalidade do crédito |
| `hoehe` | Valor do crédito na escala histórica transformada |
| `sparkont` | Poupança |
| `beszeit` | Tempo no emprego |
| `rate` | Faixa da parcela em relação à renda disponível |
| `famges` | Categoria combinada de sexo e estado civil |
| `buerge` | Outro solicitante ou fiador |
| `wohnzeit` | Tempo na residência |
| `verm` | Patrimônio |
| `alter` | Idade |
| `weitkred` | Outros planos de pagamento parcelado |
| `wohn` | Tipo de moradia |
| `bishkred` | Faixa da quantidade de créditos no banco |
| `beruf` | Categoria profissional |
| `pers` | Faixa de pessoas financeiramente dependentes |
| `telef` | Telefone fixo no nome do cliente |
| `gastarb` | Trabalhador estrangeiro |
| `kredit` | Alvo: crédito ruim (0) ou bom (1) |

Diversas colunas usam códigos de categorias, e não quantidades. Os significados completos estão em [data/codetable.txt](data/codetable.txt) e são apresentados no terminal durante a simulação.

## Método

### Análise dos dados

A execução registra quantidade de exemplos, distribuição das classes, valores ausentes, duplicatas e estatísticas descritivas. Gera gráficos de distribuição das classes, idade e duração do crédito. Na execução inicial foram observados **zero valores ausentes e zero linhas duplicadas**.

As classes são desbalanceadas: 70% de créditos bons e 30% ruins. Por isso, acurácia isolada não é suficiente. Nesta versão, todas as 20 variáveis são usadas; não foi realizada seleção de atributos nem otimização de hiperparâmetros.

### Modelagem

1. Verificar estrutura, rótulos e dados ausentes; registrar duplicatas e estatísticas.
2. Separar 80% para treino e 20% para teste, com estratificação e semente 42.
3. Ajustar codificação one-hot das categorias somente no treino, dentro de uma Pipeline.
4. Treinar árvore com profundidade máxima 5 e mínimo de 10 registros por folha. São escolhas iniciais fixas, não parâmetros otimizados no teste.
5. Comparar com um classificador que sempre prevê a classe majoritária.
6. Avaliar acurácia, acurácia balanceada, precisão, recall, F1, AUC para crédito ruim e matriz de confusão. Contabilizar créditos ruins classificados como bons.

Gráficos e estatísticas da base completa são descritivos. O teste deve permanecer reservado para avaliação; ajustes posteriores devem usar validação ou validação cruzada dentro do treino.

### Relação entre métricas técnicas e objetivo de negócio

| Métrica ou contagem | Interpretação no projeto |
|---|---|
| Acurácia | Proporção total de classificações corretas |
| Acurácia balanceada | Média da sensibilidade das duas classes; considera o desbalanceamento |
| Precisão para crédito ruim | Entre os classificados como ruins, quantos realmente eram ruins |
| Sensibilidade (recall) para crédito ruim | Entre os ruins reais, quantos foram identificados |
| F1 para crédito ruim | Equilíbrio entre precisão e sensibilidade dessa classe |
| AUC-ROC para crédito ruim | Capacidade de ordenar os exemplos por risco ao variar o limiar |
| Ruim previsto como bom | Erro associado a potencial exposição ao risco de não pagamento |
| Bom previsto como ruim | Erro associado a potencial perda de oportunidade de negócio |

Essas contagens são indicadores de negócio simulados. Não foi estimado prejuízo monetário, pois o experimento não define custos reais, taxas de recuperação ou uma política de concessão.

## Resultados e interpretação

Resultados da execução inicial com semente 42, **800 registros de treino e 200 de teste**. O teste contém 60 créditos ruins e 140 bons. Os números abaixo representam esta divisão específica e devem ser atualizados caso a implementação mude.

| Indicador no teste | Árvore de decisão | Referência: sempre bom |
|---|---:|---:|
| Acurácia | 74,0% | 70,0% |
| Acurácia balanceada | 65,2% | 50,0% |
| Precisão para crédito ruim | 59,1% | 0,0%* |
| Sensibilidade para crédito ruim | 43,3% | 0,0% |
| F1 para crédito ruim | 50,0% | 0,0%* |
| AUC-ROC para crédito ruim | 0,760 | 0,500 |
| Créditos ruins previstos como bons | 34 | 60 |

\* A referência não prevê nenhum crédito ruim; o relatório atribui zero às métricas sem denominador válido, conforme `zero_division=0`.

Matriz de confusão da árvore:

| Classe real / prevista | Ruim | Bom |
|---|---:|---:|
| Ruim | 26 | 34 |
| Bom | 18 | 122 |

**Leitura técnica:** a árvore supera a referência em 4 pontos percentuais de acurácia e em aproximadamente 15,2 pontos de acurácia balanceada. Detecta 26 dos 60 créditos ruins, mas deixa passar 34. O resultado mostra alguma capacidade preditiva nesta amostra, com sensibilidade ainda limitada para o objetivo de identificar maus riscos.

**Leitura de negócio:** se as previsões fossem usadas como uma regra hipotética de concessão, 34 maus riscos seriam tratados como bons e 18 bons riscos seriam tratados como ruins. Em relação à referência, são 26 maus riscos adicionais identificados, com o custo de classificar incorretamente esses 18 bons riscos. Isso não demonstra redução financeira real nem valida a adoção do modelo em produção.

**Conclusão do experimento inicial:** a árvore é uma referência inicial útil para estudar o problema, mas os erros na classe ruim continuam relevantes. Uma próxima investigação pode avaliar balanceamento de classes, parâmetros e limiares em validação dentro do treino. Não foram realizados testes de significância ou estimativas de incerteza; uma única divisão não demonstra superioridade geral.

### Limitações

- Base pequena, histórica e com sobreamostragem de créditos ruins; não representa automaticamente o cenário atual.
- Valores monetários transformados e ausência de custos operacionais reais.
- Ausência de validação externa, temporal e de avaliação formal de equidade.
- Atributos pessoais, como idade, categoria combinada de sexo/estado civil e condição de trabalhador estrangeiro, exigem discussão sobre possíveis vieses. O uso no experimento não implica adequação para decisão real.
- Parâmetros fixos e uma única separação treino/teste; a avaliação não esgota o problema.
- As análises apresentadas não permitem atribuir causalidade aos atributos.

## Resultados gerados

`results/` recebe:

- `metrics.json`: resultados da árvore e do baseline, sem métricas inventadas.
- `data_summary.json`: contagens e estatísticas descritivas.
- `analise_exploratoria.png`: classes, idade e duração do crédito.
- `matriz_confusao.png`: linhas reais e colunas previstas, na ordem Ruim/Bom.
- `model.joblib`: pipeline treinada, incluindo pré-processamento.

No modo interativo, os valores devem seguir os códigos do dicionário. Enter preenche uma mediana apenas para demonstração; esse preenchimento não representa uma avaliação real de um cliente.

## Estrutura

```text
main.py            # Carregamento, avaliação, gráficos e interação
model.py           # Separação dos dados e pipeline de treinamento
terminal.py        # Campos, opções e apresentação em português
data/              # Base original e dicionário
requirements.txt   # Dependências
results/           # Artefatos gerados localmente
```

## Registro das atividades de desenvolvimento

| Atividade | Estado | Evidência |
|---|---|---|
| Definição do problema e enquadramento | Registrado | Contexto e objetivos deste README |
| Recuperação e integração da base | Implementada | Arquivos em `data/` |
| Separação estratificada e pré-processamento no treino | Implementados | `model.py` |
| Treinamento e comparação com referência | Executados | `results/metrics.json` após execução |
| Análise exploratória e matriz de confusão | Geradas | Imagens e resumo em `results/` |
| Simulação com interface em português | Implementada e verificada | `main.py` e `terminal.py` |
| Verificação de isolamento entre treino e teste e recarga do modelo | Realizada | Verificação local da execução inicial |
| Discussão dos resultados e limitações | Registrada | Seções de resultados e limitações |

## Referências

- [South German Credit - UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/573/south+german+credit).
- [Identificador DOI do dataset](https://doi.org/10.24432/C5QG88).
- [Dicionário original das variáveis](data/codetable.txt).
- [Código anterior usado como ponto de partida](https://github.com/thmsVDC/INATEL-avaliacao-global-2).
