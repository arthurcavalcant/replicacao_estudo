"""
Arquivo de Configuração para Replicação KGFakeNet Shallow Learning
"""

import os

# Caminhos
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'LIAR-PLUS', 'dataset', 'tsv')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')

# Criar diretórios se não existirem
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Caminhos dos datasets
TRAIN_PATH = os.path.join(DATA_DIR, 'train2.tsv')
VAL_PATH = os.path.join(DATA_DIR, 'val2.tsv')
TEST_PATH = os.path.join(DATA_DIR, 'test2.tsv')

# Classes
CLASS_LABELS = ['pants-fire', 'false', 'barely-true', 'half-true', 'mostly-true', 'true']
CLASS_MAPPING = {label: idx for idx, label in enumerate(CLASS_LABELS)}

# Configuração TF-IDF
TFIDF_CONFIG = {
    'max_features': 5000,
    'ngram_range': (1, 3),
    'min_df': 2,
    'max_df': 0.8,
    'stop_words': 'english'
}

# Hiperparâmetros dos Modelos - Simplificados para treinamento mais rápido
SVM_PARAMS = {
    'C': [0.1, 1],
    'kernel': ['linear'],  # Apenas kernel linear - muito mais rápido
    'max_iter': [1000]
}

RF_PARAMS = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20],
    'min_samples_split': [5],
    'random_state': [42]
}

XGB_PARAMS = {
    'n_estimators': [100, 200],
    'max_depth': [3, 6],
    'learning_rate': [0.1],
    'random_state': [42]
}

LR_PARAMS = {
    'C': [0.1, 1, 10],
    'penalty': ['l2'],
    'solver': ['lbfgs'],  # Solver mais rápido
    'max_iter': [1000],
    'random_state': [42]
}

# Semente aleatória para reprodutibilidade
RANDOM_SEED = 42


