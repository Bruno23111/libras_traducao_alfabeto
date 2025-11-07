# 🤖 Tradutor de Libras (Classificação de Imagens)

[![Status do Projeto](https://img.shields.io/badge/Status-Em%20Desenvolvimento-blue)](https://#)

Este projeto é um pipeline de Machine Learning para treinar e avaliar um modelo de visão computacional capaz de reconhecer letras estáticas da **Língua Brasileira de Sinais (Libras)** a partir de imagens.

O sistema utiliza **Transfer Learning** com a arquitetura **MobileNetV2** para alcançar alta acurácia com dados de treinamento customizados.

## ✨ Funcionalidades Principais

* **Treinamento Eficiente:** Utiliza Transfer Learning com a MobileNetV2 pré-treinada na ImageNet.
* **Data Augmentation:** Aumenta artificialmente o dataset de treino para criar um modelo mais robusto (rotação, zoom, translação, etc.).
* **Treinamento em 2 Fases:**
    1.  **Warm-up:** Treina apenas o classificador (camadas superiores) com a base congelada.
    2.  **Fine-Tuning:** Descongela parte da rede e continua o treino com uma taxa de aprendizado menor para ajustar os pesos finos.
* **Avaliação Detalhada:** Fornece um relatório de classificação completo (Precisão, Recall, F1-Score) para cada letra, além da acurácia geral.

## 🔧 Tecnologias Utilizadas

* Python 3.x
* TensorFlow (Keras)
* Scikit-learn (para relatórios de métricas)
* NumPy
* OpenCV (implícito pelo Keras para processamento de imagem)

## 📂 Estrutura do Projeto

Para que os scripts funcionem corretamente, o projeto deve seguir a estrutura de pastas abaixo:

```
seu_projeto/
│
├── data/
│   ├── train/              <-- Imagens para treino e validação
│   │   ├── A/
│   │   ├── B/
│   │   └── ... (outras classes)
│   │
│   └── test/               <-- Imagens APENAS para teste final
│       ├── A/
│       ├── B/
│       └── ... (outras classes)
│
├── modelos_salvos/         <-- Modelos treinados (.h5) são salvos aqui
│
├── train_images.py         <-- Script de Treinamento
└── evaluate_images.py      <-- Script de Avaliação
```

## 🚀 Como Executar

Siga os passos abaixo para treinar e avaliar seu próprio modelo.

### 1. Pré-requisitos (Instalação)

Recomenda-se criar um ambiente virtual (venv) para isolar as dependências.

1.  Clone este repositório:
    ```bash
    git clone https://[URL_DO_SEU_REPOSITORIO]
    cd [NOME_DO_REPOSITORIO]
    ```

2.  Crie um ambiente virtual (opcional, mas recomendado):
    ```bash
    python -m venv venv
    source venv/bin/activate  # No Linux/macOS
    .\venv\Scripts\activate   # No Windows
    ```

3.  Instale as dependências. (Crie um arquivo `requirements.txt` com `tensorflow` e `scikit-learn`).
    ```bash
    pip install tensorflow scikit-learn numpy
    ```

### 2. Preparação dos Dados

* Adicione suas imagens de **treino** em `data/train/`, separadas por pastas (ex: `data/train/A`, `data/train/B`, etc.).
* Adicione suas imagens de **teste** (que o modelo nunca viu) em `data/test/`, seguindo a mesma estrutura de pastas.

### 3. Treinamento do Modelo

Execute o script de treinamento. O processo passará automaticamente pela Fase 1 (Warm-up) e Fase 2 (Fine-Tuning).

```bash
python train_images.py
```

* **Saída:** O modelo treinado será salvo como `modelos_salvos/tradutor_libras_modelo_novo.h5`.
* **Importante:** O script também imprimirá no console um **mapeamento de classes** (ex: `{0: 'A', 1: 'B', ...}`). Guarde este mapa, ele é essencial para interpretar as previsões do modelo em sua aplicação final (ex: em JavaScript).

### 4. Avaliação do Modelo

Para medir a performance do modelo no conjunto de teste, execute o script de avaliação.


```bash
python evaluate_images.py
```

* **Saída:** Você verá no console a Acurácia Geral e um Relatório de Classificação detalhado, mostrando a performance do modelo para cada letra individualmente.

## 🧠 Detalhes do Pipeline

### `train_images.py`

* **`create_data_generators`**: Carrega imagens de `data/train`. Aplica **Data Augmentation** (rotação, zoom, etc.) no conjunto de treino e separa 20% dos dados para validação (`validation_split=0.2`).
* **`build_model`**: Constrói o modelo usando a base **MobileNetV2** (sem o topo) e adiciona camadas `GlobalAveragePooling2D`, `Dense(128)`, `Dropout(0.3)` e a camada final `Dense(num_classes, 'softmax')`.
* **Fase 1 (Warm-up)**: Congela a base `MobileNetV2` e treina apenas as novas camadas superiores por 10 épocas com `LR=0.001`.
* **Fase 2 (Fine-Tuning)**: Descongela as camadas após o bloco 100 da `MobileNetV2` (`fine_tune_at=100`) e re-compila o modelo com um `LR` 10x menor (`0.0001`). Continua o treinamento por mais 10 épocas.
* **Finalização**: Salva o modelo final em `MODELO_SALVO_PATH`.

### `evaluate_images.py`

* **`load_test_data`**: Carrega os dados de `data/test`. **Importante:** Apenas normaliza os pixels (`rescale=1./255`) e **NÃO** aplica data augmentation nem embaralha os dados (`shuffle=False`).
* **Carregamento**: Carrega o modelo `.h5` salvo.
* **Avaliação Geral**: Usa `model.evaluate()` para obter a Perda (Loss) e Acurácia (Accuracy) totais.
* **Relatório Detalhado**: Usa `model.predict()` para obter as previsões e `sklearn.metrics.classification_report` para comparar as previsões (`y_pred`) com os rótulos verdadeiros (`y_true`).

---
