"""
Fase 2: Extração de Features - Abordagem Shallow Learning
"""

import pandas as pd
import numpy as np
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix
import pickle
from typing import Tuple, List
from tqdm import tqdm
from config import *

class FeatureExtractor:
    """Extrair features usando abordagens de shallow learning"""

    def __init__(self):
        self.tfidf_stmt = TfidfVectorizer(**TFIDF_CONFIG)
        self.tfidf_just = TfidfVectorizer(**TFIDF_CONFIG)
        self.tfidf_subject = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
        self.nlp = None

    def load_spacy_model(self):
        """Carregar modelo spaCy para processamento de NLP"""
        try:
            self.nlp = spacy.load('en_core_web_sm')
            print("Modelo spaCy carregado: en_core_web_sm")
        except:
            print("Modelo spaCy não encontrado. Execute: python -m spacy download en_core_web_sm")
            print("Continuando sem features NLP avançadas...")
            self.nlp = None

    def extract_triplets_shallow(self, text: str) -> List[Tuple[str, str, str]]:
        """Extrair triplas sujeito-predicado-objeto usando abordagem baseada em regras"""
        if not self.nlp or not text or len(text.strip()) == 0:
            return []

        try:
            doc = self.nlp(text[:1000000])  # Limitar tamanho para performance
            triplets = []

            for sent in doc.sents:
                for token in sent:
                    # Encontrar verbo com sujeito
                    if token.dep_ == "nsubj" and token.head.pos_ == "VERB":
                        subject = token.text
                        predicate = token.head.text

                        # Encontrar objeto
                        for child in token.head.children:
                            if child.dep_ in ["dobj", "pobj", "attr", "dative"]:
                                obj = child.text
                                triplets.append((subject, predicate, obj))
                                break

            return triplets
        except Exception as e:
            return []

    def compute_kg_features_shallow(self, statements: pd.Series,
                                    justifications: pd.Series) -> np.ndarray:
        """Computar features de grafo de conhecimento shallow"""
        print("Extraindo features KG shallow...")
        kg_features = []

        for stmt, just in tqdm(zip(statements, justifications), total=len(statements)):
            stmt_triplets = self.extract_triplets_shallow(str(stmt))
            just_triplets = self.extract_triplets_shallow(str(just))

            # Sobreposição de entidades
            stmt_entities = set()
            for t in stmt_triplets:
                stmt_entities.add(t[0].lower())
                stmt_entities.add(t[2].lower())

            just_entities = set()
            for t in just_triplets:
                just_entities.add(t[0].lower())
                just_entities.add(t[2].lower())

            entity_union = stmt_entities.union(just_entities)
            entity_overlap = len(stmt_entities.intersection(just_entities)) / len(entity_union) if len(entity_union) > 0 else 0

            # Sobreposição de predicados
            stmt_predicates = set([t[1].lower() for t in stmt_triplets])
            just_predicates = set([t[1].lower() for t in just_triplets])

            pred_union = stmt_predicates.union(just_predicates)
            pred_overlap = len(stmt_predicates.intersection(just_predicates)) / len(pred_union) if len(pred_union) > 0 else 0

            # Contagens de triplas
            stmt_triplet_count = len(stmt_triplets)
            just_triplet_count = len(just_triplets)

            kg_features.append([
                entity_overlap,
                pred_overlap,
                stmt_triplet_count,
                just_triplet_count
            ])

        return np.array(kg_features)

    def compute_similarity_features(self, X_stmt, X_just) -> np.ndarray:
        """Computar similaridade de cosseno entre statements e justifications"""
        print("Computando features de similaridade...")
        similarities = []

        for i in tqdm(range(X_stmt.shape[0])):
            sim = cosine_similarity(X_stmt[i], X_just[i])[0][0]
            similarities.append(sim)

        return np.array(similarities).reshape(-1, 1)

    def extract_metadata_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extrair features de metadados das informações do speaker e contagens históricas"""
        print("Extraindo features de metadados...")

        # Contagens históricas
        count_cols = [
            'barely_true_counts', 'false_counts', 'half_true_counts',
            'mostly_true_counts', 'pants_on_fire_counts'
        ]
        counts = df[count_cols].values.astype(float)

        # Totais e proporções
        total_counts = counts.sum(axis=1, keepdims=True)
        # Evitar divisão por zero
        total_counts = np.where(total_counts == 0, 1, total_counts)
        count_ratios = counts / total_counts

        # Codificação de afiliação partidária (one-hot para top partidos)
        top_parties = df['party_affiliation'].value_counts().head(5).index
        party_features = np.zeros((len(df), len(top_parties)))
        for i, party in enumerate(top_parties):
            party_features[:, i] = (df['party_affiliation'] == party).astype(int)

        # Combinar todas as features de metadados
        metadata = np.hstack([
            counts,
            count_ratios,
            total_counts,
            party_features
        ])

        return metadata

    def extract_text_statistics(self, df: pd.DataFrame) -> np.ndarray:
        """Extrair features estatísticas do texto"""
        print("Extraindo estatísticas de texto...")

        features = []
        for _, row in tqdm(df.iterrows(), total=len(df)):
            stmt = str(row['statement_clean'])
            just = str(row['justification_clean'])

            # Features de tamanho
            stmt_len = len(stmt.split())
            just_len = len(just.split())
            len_ratio = stmt_len / max(just_len, 1)

            # Features baseadas em caracteres
            stmt_char_len = len(stmt)
            just_char_len = len(just)

            # Contagem de pontuação (usando texto original)
            stmt_orig = str(row['statement'])
            just_orig = str(row['justification'])
            stmt_punct = sum(1 for c in stmt_orig if c in '!?.')
            just_punct = sum(1 for c in just_orig if c in '!?.')

            # Sobreposição de palavras
            stmt_words = set(stmt.split())
            just_words = set(just.split())
            word_overlap = len(stmt_words.intersection(just_words)) / len(stmt_words.union(just_words)) if len(stmt_words.union(just_words)) > 0 else 0

            features.append([
                stmt_len, just_len, len_ratio,
                stmt_char_len, just_char_len,
                stmt_punct, just_punct,
                word_overlap
            ])

        return np.array(features)

    def fit_transform_train(self, train_df: pd.DataFrame) -> Tuple[csr_matrix, np.ndarray]:
        """Ajustar nos dados de treino e transformar"""
        print("\n=== Extraindo Features de Treino ===")

        # Carregar modelo spaCy
        self.load_spacy_model()

        # Features TF-IDF
        print("Computando features TF-IDF...")
        X_stmt_tfidf = self.tfidf_stmt.fit_transform(train_df['statement_clean'])
        X_just_tfidf = self.tfidf_just.fit_transform(train_df['justification_clean'])
        X_subj_tfidf = self.tfidf_subject.fit_transform(train_df['subject_clean'])

        print(f"TF-IDF Statement shape: {X_stmt_tfidf.shape}")
        print(f"TF-IDF Justification shape: {X_just_tfidf.shape}")

        # Features de similaridade
        sim_features = self.compute_similarity_features(X_stmt_tfidf, X_just_tfidf)

        # Features de metadados
        metadata_features = self.extract_metadata_features(train_df)

        # Estatísticas de texto
        text_stats = self.extract_text_statistics(train_df)

        # Features KG (opcional - pode ser lento)
        if self.nlp:
            kg_features = self.compute_kg_features_shallow(
                train_df['statement_clean'],
                train_df['justification_clean']
            )
        else:
            kg_features = np.zeros((len(train_df), 4))

        # Combinar todas as features
        print("Combinando features...")
        dense_features = np.hstack([
            sim_features,
            metadata_features,
            text_stats,
            kg_features
        ])

        # Converter para sparse e concatenar
        X_combined = hstack([
            X_stmt_tfidf,
            X_just_tfidf,
            X_subj_tfidf,
            csr_matrix(dense_features)
        ])

        # Extrair labels
        y = train_df['label'].map(CLASS_MAPPING).values

        # Verificar valores NaN nos labels
        if pd.isna(y).any():
            print(f"AVISO: Encontrados {pd.isna(y).sum()} valores NaN nos labels")
            print(f"Labels únicos nos dados: {train_df['label'].unique()}")
            print(f"Labels esperados: {list(CLASS_MAPPING.keys())}")
            # Remover linhas com labels NaN
            valid_mask = ~pd.isna(y)
            X_combined = X_combined[valid_mask]
            y = y[valid_mask]
            print(f"Após remover labels NaN: {len(y)} amostras")

        print(f"Shape final das features: {X_combined.shape}")
        print(f"Shape dos labels: {y.shape}")

        return X_combined, y

    def transform(self, df: pd.DataFrame) -> Tuple[csr_matrix, np.ndarray]:
        """Transformar dados de validação/teste usando transformers ajustados"""
        print("\n=== Transformando Features ===")

        # Features TF-IDF (usando transformers ajustados)
        print("Computando features TF-IDF...")
        X_stmt_tfidf = self.tfidf_stmt.transform(df['statement_clean'])
        X_just_tfidf = self.tfidf_just.transform(df['justification_clean'])
        X_subj_tfidf = self.tfidf_subject.transform(df['subject_clean'])

        # Features de similaridade
        sim_features = self.compute_similarity_features(X_stmt_tfidf, X_just_tfidf)

        # Features de metadados
        metadata_features = self.extract_metadata_features(df)

        # Estatísticas de texto
        text_stats = self.extract_text_statistics(df)

        # Features KG
        if self.nlp:
            kg_features = self.compute_kg_features_shallow(
                df['statement_clean'],
                df['justification_clean']
            )
        else:
            kg_features = np.zeros((len(df), 4))

        # Combinar todas as features
        dense_features = np.hstack([
            sim_features,
            metadata_features,
            text_stats,
            kg_features
        ])

        X_combined = hstack([
            X_stmt_tfidf,
            X_just_tfidf,
            X_subj_tfidf,
            csr_matrix(dense_features)
        ])

        y = df['label'].map(CLASS_MAPPING).values

        # Verificar valores NaN nos labels
        if pd.isna(y).any():
            print(f"AVISO: Encontrados {pd.isna(y).sum()} valores NaN nos labels")
            print(f"Labels únicos nos dados: {df['label'].unique()}")
            # Remover linhas com labels NaN
            valid_mask = ~pd.isna(y)
            X_combined = X_combined[valid_mask]
            y = y[valid_mask]
            print(f"Após remover labels NaN: {len(y)} amostras")

        print(f"Shape final das features: {X_combined.shape}")

        return X_combined, y

    def save(self, path: str):
        """Salvar feature extractor"""
        with open(path, 'wb') as f:
            pickle.dump({
                'tfidf_stmt': self.tfidf_stmt,
                'tfidf_just': self.tfidf_just,
                'tfidf_subject': self.tfidf_subject
            }, f)
        print(f"Feature extractor salvo em {path}")

    def load(self, path: str):
        """Carregar feature extractor"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.tfidf_stmt = data['tfidf_stmt']
            self.tfidf_just = data['tfidf_just']
            self.tfidf_subject = data['tfidf_subject']
        print(f"Feature extractor carregado de {path}")


if __name__ == "__main__":
    # Carregar dados pré-processados
    print("Carregando dados pré-processados...")
    train_df = pd.read_pickle(os.path.join(OUTPUT_DIR, 'train_clean.pkl'))
    val_df = pd.read_pickle(os.path.join(OUTPUT_DIR, 'val_clean.pkl'))
    test_df = pd.read_pickle(os.path.join(OUTPUT_DIR, 'test_clean.pkl'))

    # Extrair features
    extractor = FeatureExtractor()
    X_train, y_train = extractor.fit_transform_train(train_df)
    X_val, y_val = extractor.transform(val_df)
    X_test, y_test = extractor.transform(test_df)

    # Salvar features
    print("\nSalvando features...")
    pickle.dump((X_train, y_train), open(os.path.join(OUTPUT_DIR, 'train_features.pkl'), 'wb'))
    pickle.dump((X_val, y_val), open(os.path.join(OUTPUT_DIR, 'val_features.pkl'), 'wb'))
    pickle.dump((X_test, y_test), open(os.path.join(OUTPUT_DIR, 'test_features.pkl'), 'wb'))

    # Salvar extractor
    extractor.save(os.path.join(MODELS_DIR, 'feature_extractor.pkl'))

    print("\nFase 2 completa: Extração de features finalizada!")

