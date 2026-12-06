# Detecção de Fraude em Cartão de Crédito

Projeto prático desenvolvido em Python (Google Colab) para detectar transações fraudulentas em um cenário altamente desbalanceado, onde apenas **0,17%** das transações são fraudes.

## 1. O Problema e o Desbalanceamento

Na base de dados utilizada ([`creditcard.csv`](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)), cerca de **99,83%** das transações são normais (`Class = 0`) e apenas **0,17%** são fraudes (`Class = 1`).

Por isso, a **acurácia engana**: um modelo ingênuo que classifique todas as transações como normais atinge 99,83% de acurácia, mas não detecta nenhuma fraude (Recall = 0%). Assim, o foco da avaliação vai para a classe de fraude (`Class = 1`):
- **Recall**: quantas fraudes reais o modelo conseguiu capturar.
- **Precisão**: das transações marcadas como fraude, quantas realmente eram fraude.
- **F1-Score**: equilíbrio entre Precisão e Recall.
- **Curva Precisão-Recall (PR-AUC)**: mais informativa que a Curva ROC em datasets desbalanceados.

## 2. Preparação dos Dados

- **Carregamento direto via URL**: o dataset é lido diretamente com `pd.read_csv(URL)`, sem necessidade de versionar o arquivo CSV no repositório (que ultrapassa o limite de 100 MB do GitHub).
- **Transformação Logarítmica**: aplicação de `np.log1p` na coluna `Amount` para reduzir a assimetria dos valores.
- **Divisão Estratificada**: `train_test_split(..., stratify=y)` mantendo a proporção exata de fraudes no treino (80%) e no teste (20%).
- **Padronização**: `StandardScaler` ajustado apenas nos dados de treino para evitar *data leakage*.

## 3. Comparação entre Modelos

No notebook [`fraude_cartao_credito.ipynb`](fraude_cartao_credito.ipynb), são treinados e comparados:
- **Regressão Logística** (baseline)
- **Random Forest** com `class_weight='balanced'`
- **XGBoost** com `scale_pos_weight` ajustado pela razão entre classes

Os modelos são avaliados via `classification_report`, **Curva ROC** e **Curva Precisão-Recall**. *(Execute o notebook no Google Colab para gerar e salvar as tabelas e gráficos de saída com os valores exatos da execução.)*

## 4. Limiar de Decisão e Explicabilidade (SHAP)

- **Limiar de Decisão**: redução do limiar padrão de `0.5` para `0.3`, priorizando o aumento do **Recall** para deixar passar menos fraudes.
- **GridSearchCV**: busca de hiperparâmetros em `Pipeline` (`StandardScaler` + modelo) otimizando diretamente pelo `recall`.
- **Explicabilidade**: análise da importância das variáveis no XGBoost e uso do **SHAP** (`TreeExplainer`) para identificar quais componentes (`V1`–`V28`, `Time`, `Amount_log`) mais influenciaram cada decisão.

## 5. Evoluções Aplicadas

Além do fluxo base, o notebook inclui:
1. Comparação direta entre **Undersampling** (`RandomUnderSampler`) e **Oversampling** (`SMOTE`) avaliada pelo Recall.
2. **Random Forest** encapsulado em `Pipeline` com ajuste de limiar para `0.3`.

## Como Executar

1. Abra o arquivo [`fraude_cartao_credito.ipynb`](fraude_cartao_credito.ipynb) no **Google Colab**.
2. Execute todas as células em ordem (`Runtime > Run all`).
3. Salve o notebook com as saídas (`Ctrl+S`) antes de enviar para o GitHub.
