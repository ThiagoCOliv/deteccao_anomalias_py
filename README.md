# Detecção de Anomalias e Fraudes

Este projeto desenvolve e avalia modelos de Machine Learning para a identificação de transações fraudulentas, lidando com um cenário de **extremo desbalanceamento de classes** e aplicando técnicas de ajuste de limiar (*threshold*) e explicabilidade de modelos (SHAP).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ThiagoCOliv/Deteccao_Anomalias_Python/blob/main/DeteccaoAnomalias.ipynb)

---

## 1. O Problema e o Impacto do Desbalanceamento na Avaliação

### O Problema
O objetivo deste projeto é classificar transações financeiras entre **legítimas (`Class = 0`)** e **fraudulentas (`Class = 1`)** utilizando o dataset *Credit Card Fraud Detection* (composto por variáveis transformadas via PCA `V1` a `V28`, além de `Time` e `Amount`).

### Por que o desbalanceamento muda a forma de avaliar?
Na análise exploratória da variável alvo, constatou-se uma disparidade severa entre as classes:
* **Transações Legítimas (`0`):** `99,83%` (85.295 amostras no conjunto de teste)
* **Transações Fraudulentas (`1`):** `0,17%` (apenas 148 amostras no conjunto de teste)

Em cenários como este, a **Acurácia torna-se uma métrica enganosa**. Se um modelo "ingênuo" simplesmente chutar que *todas* as transações são legítimas, ele atingirá **99,83% de acurácia**, mas falhará em 100% do seu objetivo de negócio (detectar fraudes). 

Por isso, a avaliação precisa ser deslocada para métricas focadas na **classe minoritária (fraude)** e em curvas baseadas em probabilidade:
* **Recall (Revocação):** Mede quantas das fraudes reais o modelo conseguiu capturar (crucial para evitar prejuízo financeiro).
* **Precision (Precisão):** Mede quantos dos alertas de fraude gerados eram realmente fraudes (importante para não bloquear cartões de clientes legítimos).
* **F1-Score:** Média harmônica entre Precisão e Recall.
* **Curva Precision-Recall e ROC-AUC:** Avaliam a capacidade de separação do modelo em diferentes níveis de probabilidade.

---

## 2. Preparação dos Dados

Para preparar os dados antes da modelagem, foram realizadas as seguintes etapas:
1. **Transformação Logarítmica (`Amount_log`):** Aplicação de `np.log1p(df['Amount'])` para reduzir a assimetria (*skewness*) dos valores monetários das transações.
2. **Padronização (`Amount_scaled`):** Uso do `StandardScaler` na coluna `Amount` para colocar a variável na mesma escala de magnitude das componentes principais (`V1`–`V28`), evitando que valores altos dominem modelos baseados em gradiente/distância.
3. **Divisão Estratificada (Train/Test Split):** Separação dos dados em **70% para treino** e **30% para teste** (`random_state=42`) utilizando o parâmetro `stratify=y`. A estratificação é fundamental para garantir que a proporção de `0,17%` de fraudes seja mantida exatamente igual tanto no treino quanto no teste.
4. **Exploração de Técnicas de Reamostragem:** Foram estruturadas abordagens de *Undersampling* (redução aleatória da classe majoritária) e *Oversampling* com **SMOTE** (geração sintética de exemplos da classe minoritária), embora para o treinamento final tenha sido priorizado o uso de **pesos nas classes** (`class_weight="balanced"` e `scale_pos_weight`) para evitar perda de informação ou *overfitting* por dados sintéticos.

---

## 3. Comparação entre os Modelos (Classe de Fraude - `1`)

Foram treinados e avaliados diferentes algoritmos no conjunto de teste (contendo 148 fraudes reais). Abaixo está o comparativo focado exclusivamente no desempenho sobre a **classe de fraude (`1`)**:

| Modelo / Abordagem | Precision (Fraude) | Recall (Fraude) | F1-Score (Fraude) | Observações Técnicas |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression** (Baseline) | `0.87` | `0.66` | `0.75` | ROC-AUC de `0.9297`. Apresentou aviso de não convergência (`lbfgs`) devido à presença da coluna `Time` sem escala. |
| **Logistic Regression + Threshold (0.3)** | `0.85` | `0.71` | `0.77` | Uso de `Pipeline` com `StandardScaler` e redução do limiar de corte para aumentar a captura de fraudes. |
| **Random Forest** (`class_weight="balanced"`) | `0.84` | `0.76` | `0.79` | 50 árvores, `max_depth=10`. Bom ganho de recall penalizando erros na classe minoritária. |
| **XGBoost Classifier** (`scale_pos_weight=10`) | **`0.94`** | **`0.78`** | **`0.85`** | **Melhor modelo geral**, alcançando o maior equilíbrio entre precisão e revocação. |

> **Nota:** Também foi realizada uma busca de hiperparâmetros com `GridSearchCV` (focado em `recall` com validação cruzada `cv=3`) para o XGBoost, identificando `{'max_depth': 5, 'n_estimators': 100}` como a melhor configuração testada.

---

## 4. Limiar de Decisão Escolhido e Explicabilidade (SHAP)

### Limiar de Decisão (*Threshold*)
Por padrão, classificadores binários utilizam um limiar de **0.50** (se a probabilidade predita for $> 50\%$, classifica como fraude). No experimento com Regressão Logística utilizando `Pipeline`, o limiar foi reduzido para **`threshold = 0.30`**.
* **Impacto:** Ao tornar o modelo mais sensível (exigindo apenas $30\%$ de probabilidade para disparar um alerta de fraude), o **Recall subiu de `0.66` para `0.71`**, sacrificando apenas `0.02` de Precisão (de `0.87` para `0.85`) e elevando o F1-Score para `0.77`.

### O que o SHAP mostrou?
Além da importância global nativa do XGBoost (`feature_importances_`), foi utilizada a biblioteca **SHAP (SHapley Additive exPlanations)** aplicada sobre uma amostra do conjunto de teste (`x_test[:100]`) para interpretar o impacto médio de cada variável nas predições do modelo:
* **Principais variáveis direcionadoras:** O gráfico de barras (`shap.plots.bar`) revelou que as componentes **`V14`**, **`V4`**, **`V10`** e **`V12`** são, de longe, as features com maior impacto médio absoluto (`mean(|SHAP value|)`) na decisão do modelo.
* **Variáveis secundárias:** Features como `Time`, `V8`, `V26` e `V20` apresentaram contribuição moderada, enquanto as transformações de valor (`Amount`, `Amount_log`, `Amount_scaled`) tiveram impacto residual menor quando comparadas aos padrões comportamentais capturados pelas componentes principais (`V14`, `V4`, etc.).
