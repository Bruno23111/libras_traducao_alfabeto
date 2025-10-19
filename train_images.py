import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import os

# --- Configurações Principais ---
DATA_DIR_TRAIN = 'data/train'
# Usaremos uma divisão automática para validação
# Se você tiver uma pasta 'validation' separada, mude DATA_DIR_VALID
# DATA_DIR_VALID = 'data/validation' 

MODELO_SALVO_PATH = 'modelos_salvos/tradutor_libras_imgs.h5'

IMG_WIDTH, IMG_HEIGHT = 128, 128 # Imagens maiores, pois são mais realistas
BATCH_SIZE = 32
EPOCHS = 20
# ---------------------------------

def create_data_generators():
    """
    Cria geradores de dados para treino e validação a partir de pastas.
    """
    # Data Augmentation para o conjunto de treino
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2  # Vamos usar 20% dos dados de treino para validação
    )

    train_generator = train_datagen.flow_from_directory(
        DATA_DIR_TRAIN,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'  # Define este como o conjunto de treino
    )

    validation_generator = train_datagen.flow_from_directory(
        DATA_DIR_TRAIN, # Mesmo diretório do treino
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation' # Define este como o conjunto de validação
    )
    
    return train_generator, validation_generator

def build_model(num_classes):
    """
    Constrói o modelo de IA usando Transfer Learning com MobileNetV2.
    """
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)
    )
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

def main():
    print("Iniciando o projeto de IA para pastas de imagens de Libras...")

    # 1. Preparar geradores de dados
    if not os.path.exists(DATA_DIR_TRAIN):
        print(f"Erro: Pasta '{DATA_DIR_TRAIN}' não encontrada.")
        print("Certifique-se de organizar suas imagens de treino dentro desta pasta.")
        return
        
    train_gen, val_gen = create_data_generators()

    num_classes = train_gen.num_classes
    if num_classes == 0:
        print(f"Erro: Nenhuma imagem/classe encontrada em {DATA_DIR_TRAIN}.")
        return
    
    print(f"Encontradas {num_classes} classes (letras).")

    # 2. Construir o modelo
    model = build_model(num_classes=num_classes)
    
    # 3. Compilar o modelo
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\n--- Resumo do Modelo ---")
    model.summary()
    print("------------------------\n")

    # 4. Treinar o modelo
    print("Iniciando o treinamento...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen
    )

    # 5. Salvar o modelo treinado
    if not os.path.exists('modelos_salvos'):
        os.makedirs('modelos_salvos')
        
    model.save(MODELO_SALVO_PATH)
    print(f"\nTreinamento concluído! Modelo Keras salvo em: {MODELO_SALVO_PATH}")
    
    # Salva o mapeamento de classes
    print("\n--- IMPORTANTE: Mapeamento de Classes (guarde isso) ---")
    class_indices = train_gen.class_indices
    # Inverte para { 'indice': 'letra' }
    class_map = {v: k for k, v in class_indices.items()}
    print(class_map)
    print("---------------------------------------------------------")

if __name__ == '__main__':
    main()