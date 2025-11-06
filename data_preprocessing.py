"""
Fase 1: Preparação e Pré-processamento de Dados
"""

import pandas as pd
import numpy as np
import re
from typing import Tuple, Dict
import matplotlib.pyplot as plt
import seaborn as sns
from config import *

class DataPreprocessor:
    """Gerencia carregamento, limpeza e pré-processamento do dataset LIAR-PLUS"""

    def __init__(self):
        self.train_df = None
        self.val_df = None
        self.test_df = None

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Carregar dataset LIAR-PLUS dos arquivos TSV"""
        print("Carregando dataset LIAR-PLUS...")

        # Nomes das colunas baseados na documentação do LIAR-PLUS
        # Nota: Arquivos TSV têm uma coluna index extra no início, então usamos usecols para ignorá-la
        columns = [
            'index', 'id', 'label', 'statement', 'subject', 'speaker', 'speaker_job',
            'state_info', 'party_affiliation', 'barely_true_counts',
            'false_counts', 'half_true_counts', 'mostly_true_counts',
            'pants_on_fire_counts', 'context', 'justification'
        ]

        self.train_df = pd.read_csv(TRAIN_PATH, sep='\t', header=None, names=columns, usecols=columns[1:])
        self.val_df = pd.read_csv(VAL_PATH, sep='\t', header=None, names=columns, usecols=columns[1:])
        self.test_df = pd.read_csv(TEST_PATH, sep='\t', header=None, names=columns, usecols=columns[1:])

        print(f"Tamanho Treino: {len(self.train_df)}")
        print(f"Tamanho Validação: {len(self.val_df)}")
        print(f"Tamanho Teste: {len(self.test_df)}")

        return self.train_df, self.val_df, self.test_df

    def preprocess_text(self, text) -> str:
        """Limpar e pré-processar dados textuais"""
        if pd.isna(text):
            return ""

        text = str(text).lower()
        # Remover URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        # Remover caracteres especiais mas manter espaços
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        # Remover espaços extras
        text = ' '.join(text.split())

        return text

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aplicar pré-processamento ao dataframe"""
        df_clean = df.copy()

        # Remover linhas com colunas críticas faltantes (label, statement)
        print(f"Tamanho inicial: {len(df_clean)}")
        df_clean = df_clean.dropna(subset=['label', 'statement'])
        print(f"Após remover labels/statements faltantes: {len(df_clean)}")

        # Remover linhas com labels inválidos (não em CLASS_LABELS)
        valid_labels = df_clean['label'].isin(CLASS_LABELS)
        if not valid_labels.all():
            print(f"Encontrados {(~valid_labels).sum()} linhas com labels inválidos")
            print(f"Labels inválidos: {df_clean[~valid_labels]['label'].unique()}")
            df_clean = df_clean[valid_labels]
            print(f"Após remover labels inválidos: {len(df_clean)}")

        # Pré-processar colunas de texto
        df_clean['statement_clean'] = df_clean['statement'].apply(self.preprocess_text)
        df_clean['justification_clean'] = df_clean['justification'].apply(self.preprocess_text)
        df_clean['subject_clean'] = df_clean['subject'].apply(self.preprocess_text)

        # Tratar valores faltantes em metadados
        df_clean['speaker'] = df_clean['speaker'].fillna('unknown')
        df_clean['speaker_job'] = df_clean['speaker_job'].fillna('unknown')
        df_clean['state_info'] = df_clean['state_info'].fillna('unknown')
        df_clean['party_affiliation'] = df_clean['party_affiliation'].fillna('none')

        # Preencher contagens faltantes com 0
        count_columns = [
            'barely_true_counts', 'false_counts', 'half_true_counts',
            'mostly_true_counts', 'pants_on_fire_counts'
        ]
        for col in count_columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0)

        return df_clean

    def perform_eda(self, df: pd.DataFrame, split_name: str = 'train') -> Dict:
        """Realizar análise exploratória dos dados"""
        print(f"\n=== EDA para conjunto {split_name} ===")

        # Distribuição de classes
        print("\nDistribuição de classes:")
        class_dist = df['label'].value_counts()
        print(class_dist)

        # Estatísticas de tamanho de texto
        df['statement_length'] = df['statement_clean'].str.split().str.len()
        df['justification_length'] = df['justification_clean'].str.split().str.len()

        print(f"\nTamanho do Statement - Média: {df['statement_length'].mean():.2f}, "
              f"Mediana: {df['statement_length'].median():.2f}")
        print(f"Tamanho da Justification - Média: {df['justification_length'].mean():.2f}, "
              f"Mediana: {df['justification_length'].median():.2f}")

        # Dados faltantes
        print("\nDados faltantes:")
        missing = df.isnull().sum()
        print(missing[missing > 0])

        stats = {
            'class_distribution': class_dist,
            'statement_length_mean': df['statement_length'].mean(),
            'justification_length_mean': df['justification_length'].mean(),
            'total_samples': len(df)
        }

        return stats

    def visualize_data(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                       test_df: pd.DataFrame):
        """Criar visualizações para EDA"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Distribuição de classes
        class_counts = train_df['label'].value_counts()
        axes[0, 0].bar(class_counts.index, class_counts.values)
        axes[0, 0].set_title('Distribuição de Classes (Conjunto Treino)')
        axes[0, 0].set_xlabel('Label')
        axes[0, 0].set_ylabel('Contagem')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # Distribuição de tamanho de texto
        axes[0, 1].hist(train_df['statement_length'], bins=50, alpha=0.7, label='Statement')
        axes[0, 1].hist(train_df['justification_length'], bins=50, alpha=0.7, label='Justification')
        axes[0, 1].set_title('Distribuição do Tamanho dos Textos')
        axes[0, 1].set_xlabel('Número de Palavras')
        axes[0, 1].set_ylabel('Frequência')
        axes[0, 1].legend()

        # Afiliação partidária
        party_counts = train_df['party_affiliation'].value_counts().head(10)
        axes[1, 0].barh(party_counts.index, party_counts.values)
        axes[1, 0].set_title('Top 10 Afiliações Partidárias')
        axes[1, 0].set_xlabel('Contagem')

        # Correlação de contagens históricas
        count_cols = ['barely_true_counts', 'false_counts', 'half_true_counts',
                     'mostly_true_counts', 'pants_on_fire_counts']
        corr_data = train_df[count_cols].corr()
        sns.heatmap(corr_data, annot=True, fmt='.2f', ax=axes[1, 1], cmap='coolwarm')
        axes[1, 1].set_title('Correlação das Contagens Históricas')

        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, 'eda_analysis.png'), dpi=300, bbox_inches='tight')
        print(f"Visualização EDA salva em {FIGURES_DIR}/eda_analysis.png")
        plt.close()

    def process_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Pipeline completo de pré-processamento"""
        # Carregar dados
        train_df, val_df, test_df = self.load_data()

        # Limpar dados
        print("\nLimpando dados...")
        train_clean = self.clean_data(train_df)
        val_clean = self.clean_data(val_df)
        test_clean = self.clean_data(test_df)

        # Realizar EDA
        self.perform_eda(train_clean, 'treino')
        self.perform_eda(val_clean, 'validação')
        self.perform_eda(test_clean, 'teste')

        # Visualizar
        self.visualize_data(train_clean, val_clean, test_clean)

        # Salvar dados processados
        train_clean.to_pickle(os.path.join(OUTPUT_DIR, 'train_clean.pkl'))
        val_clean.to_pickle(os.path.join(OUTPUT_DIR, 'val_clean.pkl'))
        test_clean.to_pickle(os.path.join(OUTPUT_DIR, 'test_clean.pkl'))
        print(f"\nDados processados salvos em {OUTPUT_DIR}")

        return train_clean, val_clean, test_clean


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    train_df, val_df, test_df = preprocessor.process_all()
    print("\nFase 1 completa: Preparação e pré-processamento de dados finalizado!")

