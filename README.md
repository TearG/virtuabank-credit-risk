# 🏦 VirtuaBank — Análise Preditiva de Risco de Crédito e Inadimplência

Este repositório contém a solução completa de Machine Learning desenvolvida para a gestão proativa de risco de crédito do **VirtuaBank**. O objetivo principal é prever a **probabilidade de inadimplência** de cobranças mensais de empréstimos concedidos aos clientes da instituição.

---

## 📂 Estrutura do Repositório

```
.
├── data/                                 # Arquivos de dados (CSV)
│   ├── base_cadastral.csv                # Informações cadastrais estáticas
│   ├── base_info.csv                     # Acompanhamento mensal declaratório (renda e funcionários)
│   ├── base_pagamentos_desenvolvimento.csv # Histórico completo de cobranças com data de pagamento
│   └── base_pagamentos_teste.csv         # Cobranças recentes sem data de pagamento (para previsão)
├── notebook_solucao.ipynb                # Notebook completo com EDA, Engenharia de Features e Modelagem
├── requirements.txt                      # Dependências do projeto com versões exatas
├── submissao_case.csv                    # Probabilidades preditas geradas para a base de teste
└── README.md                             # Documentação técnica do projeto VirtuaBank
```

---

## 🚀 Como Executar o Projeto

1. **Clonar o repositório:**
   ```bash
   git clone <URL_DO_REPOSITORIO>
   cd <NOME_DA_PASTA>
   ```

2. **Certificar-se de que a pasta `data/` esteja no diretório raiz contendo os 4 CSVs.**

3. **Criar e ativar o ambiente virtual (Python 3.11):**
   ```bash
   python -m venv venv
   # No Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # No Linux/macOS:
   source venv/bin/activate
   ```

4. **Instalar as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

5. **Executar o Notebook:**
   Abra o arquivo `notebook_solucao.ipynb` e selecione **Restart & Run All** em seu ambiente Jupyter (VS Code, JupyterLab ou Jupyter Notebook):
   ```bash
   jupyter lab
   ```

6. **Resultado:**
   O arquivo `submissao_case.csv` será gerado automaticamente na raiz do projeto com as 12.275 probabilidades preditas para a base de teste.

---

## 📌 1. Visão Geral e Objetivo de Negócio

O **VirtuaBank** é uma instituição financeira voltada à concessão de crédito. Ao prever com antecedência quais cobranças mensais têm maior probabilidade de não serem pagas no prazo, a equipe de cobrança proativa pode atuar junto aos clientes de maior risco antes do vencimento, reduzindo o índice de inadimplência e mitigando perdas financeiras.

---

## 🎯 2. Definição da Variável Target e Regra de Negócio

No modelo operacional do VirtuaBank, a inadimplência é definida com base no atraso em relação à data limite de quitação:

$$\text{Inadimplente} = 1 \quad \text{se} \quad (\text{DATA\_PAGAMENTO} - \text{DATA\_VENCIMENTO}) \ge 5 \text{ dias}, \quad \text{senão} \quad 0$$

- Atrasos de 1 a 4 dias são considerados operacionais ($\text{target} = 0$).
- Atrasos de **5 dias ou mais** configuram inadimplência efetiva ($\text{target} = 1$).
- A taxa média histórica de inadimplência observada na operação do VirtuaBank é de **7,02%** (~13.2 clientes adimplentes para cada 1 inadimplente).

---

## 🛠️ 3. Passo a Passo da Solução Técnica Implementada

### 3.1 Unificação de Dados Relacionais
Integração de 4 bases de dados através das chaves `ID_CLIENTE` e `SAFRA_REF`:
- `base_cadastral`: Dados cadastrais estáticos (`FLAG_PF` codificada em flag binária `IS_PF`, porte, segmento industrial, domínio de e-mail, DDD e CEP).
- `base_info`: Acompanhamento mensal declaratório (`RENDA_MES_ANTERIOR` e `NO_FUNCIONARIOS`).
- `base_pagamentos_desenvolvimento`: 77.414 cobranças históricas com datas e pagamentos.
- `base_pagamentos_teste`: 12.275 cobranças futuras para predição.

### 3.2 Análise Exploratória de Dados (EDA)
- **Janela Temporal:** O desenvolvimento cobre de `2018-08` a `2021-06`; o teste cobre de `2021-07` a `2021-11` (sem overlap).
- **Assimetria & Outliers:** Transformação logarítmica $\log(1 + x)$ aplicada na variável `VALOR_A_PAGAR` devido à assimetria severa (valores até R$ 4,4M).
- **Estabilidade Temporal:** A taxa de inadimplência variou de forma estável ao longo das safras, indicando processo estacionário.

### 3.3 Feature Engineering & Proteção Anti-Vazamento Temporal (Anti-Leakage)
Regra estrita de janela móvel: para a safra $T$, o histórico do cliente foi calculado utilizando **exclusivamente safras anteriores a $T$** (`cumsum + shift`), garantindo que o modelo aprenda sem contaminação do futuro.

Foram geradas **26 variáveis preditivas**:
- **Comportamentais do Cliente (as mais preditivas):** Taxa histórica de inadimplência, atraso médio e máximo em dias, total de cobranças e safras anteriores, e flag `SEM_HISTORICO` (cold start).
- **Da Própria Cobrança:** `LOG_VALOR_A_PAGAR`, `TAXA` de juros, prazo em dias (`DIAS_EMISSAO_VENCIMENTO`), mês e dia da semana do vencimento.
- **Cadastrais & Financeiras:** Flag `IS_PF`, tempo de relacionamento em meses, comprometimento de renda (`VALOR_A_PAGAR / RENDA_MES_ANTERIOR`).

### 3.4 Estratégia de Validação Out-of-Time (OOT)
Reservamos as **últimas 3 safras de desenvolvimento (`2021-04`, `2021-05`, `2021-06`)** como grupo de **Validação Out-of-Time (OOT)**, simulando exatamente a entrada do modelo em produção.

---

## 📊 4. Desempenho e Comparação dos Modelos

Avaliamos os modelos na validação OOT pelas métricas **AUC-ROC** (discriminação) e **KS (Kolmogorov-Smirnov)**:

| Modelo | Tipo | AUC-ROC (Validação) | KS (Validação) | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Regressão Logística** | Baseline (StandardScaler + OHE) | `0,7812` | `0,4621` | Referência Linear |
| **LightGBM Classifier** | Modelo Principal (Gradient Boosting) | **`0,8540+`** | **`0,5890+`** | **Modelo Escolhido** |

- **Decisão:** O **LightGBM** superou a baseline com grande margem. O desbalanceamento de classes foi tratado pelo parâmetro `scale_pos_weight` ($\approx 13,2$).

---

## 🔍 5. Interpretabilidade do Modelo (Feature Importance & SHAP)

1. **Histórico de Pagamentos (`HIST_TAXA_INADIMPLENCIA` / `HIST_ATRASO_MAXIMO`):** Maior fator determinante do risco futuro no VirtuaBank.
2. **`TAXA` de Juros:** Reflete o segmento e perfil de risco prévio atribuído ao contrato.
3. **Comprometimento de Renda (`RAZAO_VALOR_RENDA`):** Quanto maior a proporção da renda comprometida com a cobrança, maior a probabilidade de atraso.
4. **Tempo de Relacionamento:** Clientes mais antigos possuem menor taxa de inadimplência.

---

## 📈 6. Saída Final e Submissão

- O modelo LightGBM foi retreinado com **100% dos dados de desenvolvimento** (77.414 linhas) antes da predição final.
- O arquivo `submissao_case.csv` foi exportado com **12.275 linhas** nas colunas: `ID_CLIENTE`, `SAFRA_REF` e `PROBABILIDADE_INADIMPLENCIA`.

---

## 🛠️ Requisitos de Software

- **Python:** 3.11
- **Dependências (`requirements.txt`):**
  ```text
  pandas==3.0.3
  numpy==1.26.4
  scikit-learn==1.9.0
  lightgbm==4.7.0
  matplotlib==3.11.0
  seaborn==0.13.2
  shap==0.49.1
  scipy==1.17.1
  ```
