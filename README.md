
# Stock Intelligence

Pipeline orquestrado de previsão de demanda e monitoramento
de risco de ruptura de estoque.

**Autora:** Beatriz Ramalho Esteves

**Disciplina:** Orquestração de Workflow — PUC Minas

## 1. Contexto

O controle de estoque é um desafio recorrente no varejo,
principalmente quando existem variações na demanda e
diferentes prazos de reposição dos fornecedores.

O projeto propõe um pipeline automatizado para analisar
o histórico de vendas, prever a demanda dos próximos
sete dias e identificar produtos com risco de ruptura,
apoiando a tomada de decisão da equipe de compras.

Para o desenvolvimento, foram utilizados dados sintéticos
que simulam uma operação comercial, preservando
informações confidenciais de empresas reais.

## 2. Arquitetura

```mermaid
flowchart TD
    A[Agendamento ou trigger manual] --> B

    subgraph Prefect
        B[Ingestão de dados] --> C[Validação]
        C --> D[Feature Engineering]
        D --> E[Treinamento dos modelos]
        E --> F[Registro do modelo campeão]
        F --> G[Previsão de demanda]
        G --> H[Persistência idempotente]
    end

    F --> I[(MLflow Model Registry)]
    H --> J[(SQLite)]
    I --> K[FastAPI]
    J --> K
```

O Prefect coordena as etapas do pipeline e controla
as dependências, permitindo acompanhar o estado de
cada tarefa, tratar falhas e agendar novas execuções.

## 3. Tecnologias

| Tecnologia | Finalidade |
|---|---|
| Python | Desenvolvimento do pipeline |
| Pandas e NumPy | Processamento e transformação |
| Scikit-learn | Treinamento e avaliação dos modelos |
| Prefect | Orquestração, agendamento e retries |
| MLflow | Rastreamento e versionamento dos modelos |
| SQLite | Persistência das previsões |
| FastAPI | Consulta dos resultados e inferência |
| Docker Compose | Padronização do ambiente |
| Unittest | Testes automatizados |

## 4. Estrutura do projeto

```text
stock-intelligence/
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── validation.py
│   ├── features.py
│   ├── training.py
│   ├── tracking.py
│   ├── prediction.py
│   ├── persistence.py
│   ├── flow.py
│   └── api.py
├── tests/
│   └── test_pipeline.py
├── docs/
│   └── evidencias/
├── outputs/
├── Dockerfile
├── compose.yaml
├── requirements.txt
└── README.md
```

## 5. Execução

### Pré-requisitos

- Docker Desktop
- Docker Compose
- Git

Não é necessário instalar Python localmente, pois todas
as dependências são instaladas dentro dos containers.

Na raiz do projeto, execute:

```bash
docker compose up -d --build
docker compose ps
```

Aguarde a inicialização dos serviços.

| Serviço | Endereço |
|---|---|
| Prefect | http://localhost:4200 |
| MLflow | http://localhost:5000 |
| FastAPI | http://localhost:8000/docs |

### Execução manual do pipeline

```bash
docker compose exec pipeline prefect deployment run stock-intelligence/daily --param as_of=2026-12-14
```

O progresso pode ser acompanhado pela interface
do Prefect, na seção Flow Runs.

### Agendamento

O pipeline está configurado para executar diariamente
às 07h, no fuso horário America/Sao_Paulo.

Quando não é informada uma data de referência,
a execução utiliza o dia anterior.

O runner deve permanecer ativo para executar
as tarefas agendadas.

### Teste de resiliência

```bash
docker compose exec pipeline prefect deployment run stock-intelligence/daily --param as_of=2026-12-14 --param simulate_failure=true
```

A primeira tentativa da ingestão falha propositalmente.
O Prefect realiza uma nova tentativa após cinco segundos.

### Testes automatizados

```bash
docker compose build pipeline
docker compose run --rm --no-deps pipeline python -m unittest discover -s tests -v
```

Foram implementados cinco testes automatizados,
abrangendo qualidade dos dados, engenharia de features,
classificação de risco e idempotência.

## 6. Machine Learning

O pipeline compara três modelos de regressão para
prever a demanda acumulada dos próximos sete dias.

Foram utilizadas features relacionadas ao histórico
de vendas, médias móveis, variabilidade, categoria,
preço e informações temporais.

A separação entre treinamento, validação e teste foi
realizada cronologicamente, com intervalos de segurança
para evitar vazamento dos targets entre os conjuntos.

### Resultados na validação

Data de referência: 14/12/2026.

| Modelo | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Baseline | 46,52 | 55,24 | 41,76% |
| Random Forest | 9,77 | 12,55 | 8,77% |
| Gradient Boosting | 9,37 | 11,93 | 8,41% |

O Gradient Boosting foi selecionado por apresentar
o menor MAE na validação.

Na avaliação independente do modelo campeão,
foram obtidos os seguintes resultados:

- MAE: 9,99 unidades
- RMSE: 13,19 unidades
- WAPE: 8,09%

O modelo final é disponibilizado no MLflow Model Registry
com o nome `stock-demand-7d` e o alias `champion`.

Os resultados representam o desempenho na base sintética,
não uma validação de desempenho em produção.

## 7. Regras de negócio

A previsão de demanda é combinada com o estoque atual,
o prazo de reposição e o estoque de segurança.

Os produtos são classificados em três categorias:

- ALTO: estoque projetado menor ou igual a zero.
- ATENCAO: estoque projetado positivo, mas menor ou
  igual ao estoque de segurança.
- BAIXO: estoque projetado acima do estoque de segurança.

Para a data de referência de 14/12/2026, foram
analisados 60 produtos:

| Classificação | Produtos |
|---|---:|
| Alto risco | 18 |
| Atenção | 12 |
| Baixo risco | 30 |

Além da classificação, o pipeline calcula uma
sugestão de quantidade para reposição.

## 8. Decisões técnicas

### Escolha do Prefect

O Prefect foi escolhido por permitir a orquestração
diretamente a partir das funções Python, reduzindo a
complexidade da infraestrutura em um projeto individual.

### Idempotência

O banco SQLite utiliza uma chave primária composta
pela data de referência e pelo SKU.

A persistência substitui os registros da mesma data
dentro de uma transação, preservando o histórico
das outras datas.

A reexecução para 14/12/2026 manteve os 60 registros,
sem duplicidades.

### Resiliência

Foram configurados retries nas tarefas de ingestão,
registro do modelo e persistência.

Erros de qualidade dos dados interrompem o
processamento, evitando o treinamento com dados inválidos.

### MLflow

O MLflow permite comparar métricas e parâmetros
dos modelos, registrar o campeão e identificar
a versão utilizada nas previsões.

### Docker

O Docker Compose padroniza o ambiente de execução.
Os dados e metadados são armazenados em volumes,
permitindo sua persistência após o encerramento
dos containers.

## 9. API

| Método | Endpoint | Finalidade |
|---|---|---|
| GET | /health | Verificar disponibilidade |
| GET | /summary | Indicadores de risco |
| GET | /forecasts | Consultar previsões |
| POST | /predict | Inferência do modelo campeão |

Exemplo de consulta:

http://localhost:8000/forecasts?as_of=2026-12-14&risk=ALTO

## 10. Evidências

As evidências de execução estão disponíveis
na pasta `docs/evidencias/`.

### Execução do pipeline

![Pipeline executado](docs/evidencias/02-prefect.png)

### Teste de resiliência

![Retry do Prefect](docs/evidencias/04-retry.png)

### Testes automatizados

![Testes](docs/evidencias/09-testes.png)

## 11. Limitações e trabalhos futuros

O projeto utiliza dados sintéticos e considera
uma distribuição uniforme da demanda ao longo dos
sete dias para estimar o consumo até a reposição.

Como evoluções, são propostas:

- Integração com dados reais de ERP.
- Inclusão de pedidos de compra em trânsito.
- Monitoramento de data drift e desempenho.
- Autenticação da API para uso em produção.
- Avaliação do modelo com múltiplas janelas temporais.

## 12. Vídeo de apresentação

Link: inserir o link do vídeo após a gravação.

## 13. Encerramento do ambiente

```bash
docker compose down
```

Os dados persistidos permanecem disponíveis para
execuções futuras.
