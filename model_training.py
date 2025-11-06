"""
Fase 3: Modelagem com Algoritmos de Shallow Learning
"""

import pandas as pd
import numpy as np
import pickle
import time
import psutil
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple
from config import *

class ShallowModelTrainer:
    """Treinar e avaliar modelos de shallow learning"""

    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_models = {}

    def get_models_and_params(self) -> Dict:
        """Obter todos os modelos e seus grids de hiperparâmetros"""
        models_params = {
            'SVM': (SVC(random_state=RANDOM_SEED, class_weight='balanced'), SVM_PARAMS),
            'RandomForest': (RandomForestClassifier(class_weight='balanced'), RF_PARAMS),
            'LogisticRegression': (LogisticRegression(class_weight='balanced'), LR_PARAMS),
            'XGBoost': (XGBClassifier(random_state=RANDOM_SEED, eval_metric='mlogloss'), XGB_PARAMS),
            'NaiveBayes': (MultinomialNB(), {})  # Sem ajuste de hiperparâmetros para baseline
        }
        return models_params

    def train_model(self, model_name: str, model, param_grid: Dict,
                   X_train, y_train, X_val, y_val) -> Tuple:
        """Treinar um único modelo com ajuste de hiperparâmetros"""
        print(f"\n{'='*60}")
        print(f"Treinando {model_name}...")
        print(f"{'='*60}")

        # Validar entradas
        if pd.isna(y_train).any():
            raise ValueError(f"y_train contém {pd.isna(y_train).sum()} valores NaN")
        if pd.isna(y_val).any():
            raise ValueError(f"y_val contém {pd.isna(y_val).sum()} valores NaN")

        # Medir recursos
        process = psutil.Process()
        start_time = time.time()
        start_memory = process.memory_info().rss / 1024 / 1024  # MB

        if param_grid:
            # Grid search com validação cruzada
            print("Realizando grid search...")
            grid_search = GridSearchCV(
                model, param_grid,
                cv=3,  # 3-fold CV para velocidade
                scoring='f1_macro',
                n_jobs=-1,
                verbose=3
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            print(f"Melhores parâmetros: {best_params}")
        else:
            # Treinar sem ajuste (Naive Bayes)
            print("Treinando sem ajuste de hiperparâmetros...")
            # Converter para denso para Naive Bayes se necessário
            if model_name == 'NaiveBayes':
                X_train_dense = X_train.toarray() if hasattr(X_train, 'toarray') else X_train
                X_train_dense = np.abs(X_train_dense)  # NB requer features não-negativas
                model.fit(X_train_dense, y_train)
            else:
                model.fit(X_train, y_train)
            best_model = model
            best_params = {}

        # Medir tempo de treinamento e memória
        training_time = time.time() - start_time
        end_memory = process.memory_info().rss / 1024 / 1024
        memory_used = end_memory - start_memory

        print(f"Treinamento concluído em {training_time:.2f} segundos")
        print(f"Memória utilizada: {memory_used:.2f} MB")

        # Avaliar no conjunto de validação
        start_pred = time.time()
        if model_name == 'NaiveBayes':
            X_val_dense = X_val.toarray() if hasattr(X_val, 'toarray') else X_val
            X_val_dense = np.abs(X_val_dense)
            y_val_pred = best_model.predict(X_val_dense)
        else:
            y_val_pred = best_model.predict(X_val)
        prediction_time = time.time() - start_pred

        val_accuracy = accuracy_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred, average='macro')
        val_precision = precision_score(y_val, y_val_pred, average='macro', zero_division=0)
        val_recall = recall_score(y_val, y_val_pred, average='macro', zero_division=0)

        print(f"\nResultados Validação:")
        print(f"Acurácia: {val_accuracy:.4f}")
        print(f"F1-Score (macro): {val_f1:.4f}")
        print(f"Precision (macro): {val_precision:.4f}")
        print(f"Recall (macro): {val_recall:.4f}")
        print(f"Tempo de predição: {prediction_time:.4f} segundos")

        # Armazenar resultados
        results = {
            'model': best_model,
            'best_params': best_params,
            'val_accuracy': val_accuracy,
            'val_f1': val_f1,
            'val_precision': val_precision,
            'val_recall': val_recall,
            'training_time': training_time,
            'prediction_time': prediction_time,
            'memory_used': memory_used,
            'y_val_pred': y_val_pred
        }

        return results

    def train_all_models(self, X_train, y_train, X_val, y_val):
        """Treinar todos os modelos de shallow learning"""
        print("\n" + "="*80)
        print("FASE 3: TREINAMENTO DE MODELOS SHALLOW LEARNING")
        print("="*80)

        models_params = self.get_models_and_params()

        for model_name, (model, param_grid) in models_params.items():
            try:
                results = self.train_model(
                    model_name, model, param_grid,
                    X_train, y_train, X_val, y_val
                )
                self.results[model_name] = results
                self.best_models[model_name] = results['model']
            except Exception as e:
                print(f"Erro ao treinar {model_name}: {e}")
                continue

        # Imprimir resumo
        self.print_results_summary()

    def print_results_summary(self):
        """Imprimir resumo de todos os resultados dos modelos"""
        print("\n" + "="*80)
        print("RESUMO DOS RESULTADOS")
        print("="*80)

        if not self.results:
            print("Nenhum modelo foi treinado com sucesso!")
            return

        summary_data = []
        for model_name, results in self.results.items():
            summary_data.append({
                'Modelo': model_name,
                'Acurácia Val': f"{results['val_accuracy']:.4f}",
                'F1 Val': f"{results['val_f1']:.4f}",
                'Tempo Treino (s)': f"{results['training_time']:.2f}",
                'Tempo Pred (s)': f"{results['prediction_time']:.4f}",
                'Memória (MB)': f"{results['memory_used']:.2f}"
            })

        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))

        # Encontrar melhor modelo
        if self.results:
            best_model = max(self.results.items(), key=lambda x: x[1]['val_f1'])
            print(f"\nMelhor modelo por F1-score: {best_model[0]} (F1: {best_model[1]['val_f1']:.4f})")

    def evaluate_on_test(self, X_test, y_test) -> Dict:
        """Avaliar todos os modelos treinados no conjunto de teste"""
        print("\n" + "="*80)
        print("AVALIAÇÃO NO CONJUNTO DE TESTE")
        print("="*80)

        if not self.best_models:
            print("Nenhum modelo disponível para avaliação!")
            return {}

        test_results = {}

        for model_name, model in self.best_models.items():
            print(f"\nAvaliando {model_name} no conjunto de teste...")

            # Predizer
            if model_name == 'NaiveBayes':
                X_test_dense = X_test.toarray() if hasattr(X_test, 'toarray') else X_test
                X_test_dense = np.abs(X_test_dense)
                y_pred = model.predict(X_test_dense)
            else:
                y_pred = model.predict(X_test)

            # Métricas
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
            recall = recall_score(y_test, y_pred, average='macro', zero_division=0)

            print(f"Acurácia Teste: {accuracy:.4f}")
            print(f"F1-Score Teste: {f1:.4f}")
            print(f"Precision Teste: {precision:.4f}")
            print(f"Recall Teste: {recall:.4f}")

            # Relatório de classificação detalhado
            report = classification_report(
                y_test, y_pred,
                target_names=CLASS_LABELS,
                digits=4
            )
            print("\nRelatório de Classificação:")
            print(report)

            test_results[model_name] = {
                'accuracy': accuracy,
                'f1': f1,
                'precision': precision,
                'recall': recall,
                'predictions': y_pred,
                'report': report,
                'classification_report': report
            }

        return test_results

    def visualize_results(self, test_results: Dict):
        """Criar visualizações para resultados dos modelos"""
        if not test_results:
            print("\nNenhum resultado para visualizar!")
            return

        print("\nGerando visualizações...")

        # Comparação de performance
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Comparação de Acurácia e F1
        models = list(test_results.keys())
        accuracies = [test_results[m]['accuracy'] for m in models]
        f1_scores = [test_results[m]['f1'] for m in models]

        x_pos = np.arange(len(models))

        axes[0, 0].bar(x_pos, accuracies, alpha=0.8)
        axes[0, 0].set_xticks(x_pos)
        axes[0, 0].set_xticklabels(models, rotation=45, ha='right')
        axes[0, 0].set_ylabel('Acurácia')
        axes[0, 0].set_title('Acurácia no Teste por Modelo')
        axes[0, 0].axhline(y=0.454, color='r', linestyle='--', label='KGFakeNet (45.4%)')
        axes[0, 0].legend()
        axes[0, 0].set_ylim([0, 1])

        axes[0, 1].bar(x_pos, f1_scores, alpha=0.8, color='orange')
        axes[0, 1].set_xticks(x_pos)
        axes[0, 1].set_xticklabels(models, rotation=45, ha='right')
        axes[0, 1].set_ylabel('F1-Score (macro)')
        axes[0, 1].set_title('F1-Score no Teste por Modelo')
        axes[0, 1].axhline(y=0.450, color='r', linestyle='--', label='KGFakeNet (45.0%)')
        axes[0, 1].legend()
        axes[0, 1].set_ylim([0, 1])

        # Tempo de treinamento vs performance
        train_times = [self.results[m]['training_time'] for m in models]
        axes[1, 0].scatter(train_times, f1_scores, s=100, alpha=0.6)
        for i, model in enumerate(models):
            axes[1, 0].annotate(model, (train_times[i], f1_scores[i]),
                               xytext=(5, 5), textcoords='offset points')
        axes[1, 0].set_xlabel('Tempo de Treinamento (segundos)')
        axes[1, 0].set_ylabel('F1-Score')
        axes[1, 0].set_title('Tempo de Treinamento vs Performance')

        # Matriz de confusão para melhor modelo
        best_model_name = max(test_results.items(), key=lambda x: x[1]['f1'])[0]
        y_pred_best = test_results[best_model_name]['predictions']

        # Obter y_test das features salvas
        _, y_test = pickle.load(open(os.path.join(OUTPUT_DIR, 'test_features.pkl'), 'rb'))

        cm = confusion_matrix(y_test, y_pred_best)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS,
                   ax=axes[1, 1])
        axes[1, 1].set_title(f'Matriz de Confusão - {best_model_name}')
        axes[1, 1].set_ylabel('Label Verdadeiro')
        axes[1, 1].set_xlabel('Label Predito')

        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, 'model_results.png'), dpi=300, bbox_inches='tight')
        print(f"Visualização de resultados salva em {FIGURES_DIR}/model_results.png")
        plt.close()

    def save_models(self):
        """Salvar todos os modelos treinados"""
        if not self.best_models:
            print("Nenhum modelo para salvar!")
            return

        for model_name, model in self.best_models.items():
            path = os.path.join(MODELS_DIR, f'{model_name.lower()}_model.pkl')
            with open(path, 'wb') as f:
                pickle.dump(model, f)
            print(f"Salvo {model_name} em {path}")

    def save_results(self, test_results: Dict):
        """Salvar todos os resultados em arquivo"""
        if not self.results and not test_results:
            print("Nenhum resultado para salvar!")
            return

        results_summary = {
            'validation_results': {
                model: {
                    'accuracy': res['val_accuracy'],
                    'f1': res['val_f1'],
                    'training_time': res['training_time'],
                    'best_params': res['best_params']
                }
                for model, res in self.results.items()
            },
            'test_results': {
                model: {
                    'accuracy': res['accuracy'],
                    'f1': res['f1']
                }
                for model, res in test_results.items()
            }
        }

        # Salvar como pickle
        with open(os.path.join(OUTPUT_DIR, 'results_summary.pkl'), 'wb') as f:
            pickle.dump(results_summary, f)

        # Salvar como texto legível
        with open(os.path.join(OUTPUT_DIR, 'results_summary.txt'), 'w', encoding='utf-8') as f:
            f.write("RESULTADOS DA REPLICAÇÃO SHALLOW LEARNING\n")
            f.write("="*80 + "\n\n")

            f.write("RESULTADOS VALIDAÇÃO:\n")
            f.write("-"*80 + "\n")
            for model, res in self.results.items():
                f.write(f"\n{model}:\n")
                f.write(f"  Acurácia: {res['val_accuracy']:.4f}\n")
                f.write(f"  F1-Score: {res['val_f1']:.4f}\n")
                f.write(f"  Tempo de Treino: {res['training_time']:.2f}s\n")
                f.write(f"  Melhores Parâmetros: {res['best_params']}\n")

            f.write("\n\nRESULTADOS TESTE:\n")
            f.write("-"*80 + "\n")
            for model, res in test_results.items():
                f.write(f"\n{model}:\n")
                f.write(f"  Acurácia: {res['accuracy']:.4f}\n")
                f.write(f"  F1-Score: {res['f1']:.4f}\n")
                f.write(f"\nRelatório de Classificação:\n{res['report']}\n")

        print(f"\nResultados salvos em {OUTPUT_DIR}/results_summary.txt")


if __name__ == "__main__":
    # Carregar features
    print("Carregando features...")
    X_train, y_train = pickle.load(open(os.path.join(OUTPUT_DIR, 'train_features.pkl'), 'rb'))
    X_val, y_val = pickle.load(open(os.path.join(OUTPUT_DIR, 'val_features.pkl'), 'rb'))
    X_test, y_test = pickle.load(open(os.path.join(OUTPUT_DIR, 'test_features.pkl'), 'rb'))

    print(f"Conjunto treino: {X_train.shape}")
    print(f"Conjunto validação: {X_val.shape}")
    print(f"Conjunto teste: {X_test.shape}")

    # Treinar modelos
    trainer = ShallowModelTrainer()
    trainer.train_all_models(X_train, y_train, X_val, y_val)

    # Avaliar no conjunto de teste
    test_results = trainer.evaluate_on_test(X_test, y_test)

    # Visualizar resultados
    trainer.visualize_results(test_results)

    # Salvar tudo
    trainer.save_models()
    trainer.save_results(test_results)

    print("\nFase 3 completa: Treinamento e avaliação de modelos finalizado!")

