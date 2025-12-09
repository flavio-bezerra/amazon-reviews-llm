# Fine-Tuning de LLM para Extração de Insights em Reviews de E-commerce

## 🎯 Objetivo do Projeto

O objetivo principal deste projeto é realizar o **Fine-Tuning Supervisionado (SFT)** de um Large Language Model (LLM) compacto para transformar reviews de e-commerce não estruturados em dados de negócio altamente estruturados (JSON).

Focamos na extração de:
- **Sentimento do Cliente** (ex: Positivo, Negativo, Misto)
- **Nível de Urgência** (ex: Crítico, Alto, Baixo)
- **Categoria Técnica** (ex: Problema de Logística, Reação Adversa, Qualidade do Produto)
- **Eficácia do Produto**
- **Intenção do Cliente** (ex: Churn, Recompra)

## 💡 Proposta de Valor: Eficiência e Economia

A premissa central deste projeto é provar que **modelos menores e especializados podem superar modelos gigantes e generalistas** em tarefas específicas.

Ao realizar o fine-tuning de um modelo compacto (**TinyLlama-1.1B**) especificamente para esta tarefa, conseguimos:
1.  **Redução Drástica de Custos**: Inferência muito mais barata e rápida do que usar APIs de modelos como GPT-4 ou Claude 3.5.
2.  **Baixa Latência**: Ideal para processamento em tempo real de grandes volumes de reviews.
3.  **Privacidade**: O modelo pode rodar localmente ou em infraestrutura própria, sem enviar dados sensíveis para terceiros.
4.  **Formato Consistente**: O modelo treinado garante a saída em JSON estrito, facilitando a integração com pipelines de dados e dashboards.

## 🏗️ Estrutura do Projeto

```
.
├── src/
│   ├── data_processing.py    # Geração de dados de treino e oráculo heurístico
│   ├── evaluation.py         # Métricas avançadas, matrizes de confusão e gráficos
│   └── inference.py          # Pipeline de inferência robusto para produção
├── advanced_metrics/         # Diretório onde gráficos e relatórios são salvos
├── final_model_sft_amazon/   # Artefatos do modelo final treinado
├── sft_amazon_reviews_extraction.ipynb # Notebook principal (Treino + Avaliação)
└── requirements.txt          # Dependências do projeto
```

## 🛠️ Metodologia Técnica

### O Modelo
**TinyLlama-1.1B-Chat-v1.0**: Compacto (1.1B parâmetros), mas com base de conhecimento robusta. Refinado via QLoRA para se tornar um especialista em extração de entidades.

### Treinamento (QLoRA)
- **Quantização 4-bit**: Redução de consumo de VRAM.
- **Adaptadores LoRA**: Treinamento focado em menos de 1% dos parâmetros.
- **Hardware**: Otimizado para executar em GPUs de consumo (ex: T4, RTX 3050+).

### Data Engineering
- **Fonte**: Amazon Reviews 2023 (Categoria "All Beauty").
- **Synthetic Ground Truth**: Geração de gabaritos via heurísticas avançadas ("Teacher-Student" approach).

## 🚀 Como Executar

1.  **Instale as dependências**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Execute o Notebook**:
    Abra o arquivo `sft_amazon_reviews_extraction.ipynb` no Jupyter Lab ou VSCode.
    - O notebook contém todo o fluxo: `Data Prep` -> `Training` -> `Evaluation`.

3.  **Módulos Auxiliares**:
    - **Inferência**: Utilize `src/inference.py` para integrar o modelo em sua aplicação.
    - **Avaliação**: O script `src/evaluation.py` gera automaticamente gráficos de performance em `./advanced_metrics`.

## 📊 Resultados e Métricas

Os resultados da avaliação, incluindo matrizes de confusão para cada campo extraído e gráficos comparativos de desempenho, são salvos automaticamente na pasta:
📂 **`./advanced_metrics`**

Métricas analisadas:
- **Acurácia por Campo** (Sentiment, Urgency, Category, etc.)
- **Latência e Throughput** (Tokens/segundo)
- **Qualidade do JSON** (Taxa de parsing válido)

---
*Projeto desenvolvido com foco em Agentic Coding e MLOps.*
