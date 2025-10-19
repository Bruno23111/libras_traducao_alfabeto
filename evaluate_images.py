import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, accuracy_score
import numpy as np
import os

# --- Configurações Principais ---
DATA_DIR_TEST = 'data/test'
MODELO_PATH = 'modelos_salvos/tradutor_libras_imgs.h5'
IMG_WIDTH, IMG_HEIGHT = 128, 128
# ---------------------------------

def load_test_data(filepath):
    """
    Carrega os dados de teste da pasta de imagens.
    """
    if not os.path.exists(filepath):
        print(f"Erro: Pasta de teste '{filepath}' não encontrada.")
        return None, None

    # IMPORTANTE: Apenas normalização, SEM data augmentation para teste!
    test_datagen = ImageDataGenerator(rescale=1./255)

    test_generator = test_datagen.flow_from_directory(
        filepath,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        class_mode='categorical',
        batch_size=1,  # Processa uma imagem de cada vez
        shuffle=False  # NÃO embaralhar para manter a ordem dos labels
    )
    
    return test_generator

def main():
    print("Iniciando avaliação do modelo de Libras (Pastas de Imagens)...")

    # 1. Carregar os dados de teste
    test_gen = load_test_data(DATA_DIR_TEST)
    if test_gen is None:
        return

    # 2. Carregar o modelo treinado
    if not os.path.exists(MODELO_PATH):
        print(f"Erro: Modelo '{MODELO_PATH}' não encontrado.")
        print("Por favor, execute 'train_images.py' primeiro.")
        return
        
    print(f"Carregando modelo de '{MODELO_PATH}'...")
    model = load_model(MODELO_PATH)
    print("Modelo carregado com sucesso.")

    # 3. Avaliação básica (Acurácia Geral)
    print("\nAvaliando o modelo no conjunto de teste...")
    # model.evaluate() retorna [loss, accuracy]
    score = model.evaluate(test_gen, verbose=1)
    
    print("\n--- Resultados da Avaliação ---")
    print(f"Perda (Loss) no Teste: {score[0]:.4f}")
    print(f"Acurácia Geral no Teste: {score[1] * 100:.2f}%")
    print("---------------------------------\n")

    # 4. Relatório Detalhado (por Letra)
    print("Gerando relatório de classificação detalhado...")
    
    # Obter os labels verdadeiros
    y_true_indices = test_gen.classes
    
    # Obter os nomes das labels
    class_map = test_gen.class_indices
    target_names = [k for k, v in class_map.items()] # Pega os nomes das pastas ('A', 'B', etc)
    
    # Fazer previsões
    # Resetar o gerador antes de prever (boa prática)
    test_gen.reset()
    predictions_prob = model.predict(test_gen, verbose=1)
    
    # Converter probabilidades para a classe (índice) de maior valor
    y_pred_indices = np.argmax(predictions_prob, axis=1)

    # Imprimir o relatório
    print(classification_report(y_true_indices, y_pred_indices, target_names=target_names))

if __name__ == '__main__':
    main()