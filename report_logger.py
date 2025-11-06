"""
Report Logger - Captura e salva todos os resultados do pipeline em formato texto
"""

import os
from datetime import datetime
from typing import Dict, List
from config import OUTPUT_DIR

class ReportLogger:
    """Gerencia logging e geração de relatórios completos"""

    def __init__(self):
        self.report_file = os.path.join(OUTPUT_DIR, f'replication_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
        self.sections = []

        # Inicializa o arquivo
        with open(self.report_file, 'w', encoding='utf-8') as f:
            f.write("="*100 + "\n")
            f.write("RELATÓRIO COMPLETO - REPLICAÇÃO KGFAKENET SHALLOW LEARNING\n")
            f.write("="*100 + "\n")
            f.write(f"Data/Hora: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*100 + "\n\n")

    def add_section(self, title: str, content: str):
        """Adiciona uma seção ao relatório"""
        section = f"\n{'='*100}\n{title}\n{'='*100}\n{content}\n"
        self.sections.append(section)

        with open(self.report_file, 'a', encoding='utf-8') as f:
            f.write(section)

    def add_subsection(self, title: str, content: str):
        """Adiciona uma subseção ao relatório"""
        section = f"\n{'-'*80}\n{title}\n{'-'*80}\n{content}\n"

        with open(self.report_file, 'a', encoding='utf-8') as f:
            f.write(section)

    def log_phase_start(self, phase_name: str):
        """Registra início de uma fase"""
        content = f"Iniciado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        self.add_section(f"FASE: {phase_name}", content)

    def log_dataset_info(self, train_df, val_df, test_df):
        """Registra informações sobre o dataset"""
        content = f"""
INFORMAÇÕES DO DATASET LIAR-PLUS
--------------------------------

Tamanhos dos conjuntos:
  - Treinamento: {len(train_df)} amostras
  - Validação:   {len(val_df)} amostras
  - Teste:       {len(test_df)} amostras
  - Total:       {len(train_df) + len(val_df) + len(test_df)} amostras

Distribuição de Classes (Treinamento):
{train_df['label'].value_counts().to_string()}

Percentual de Classes (Treinamento):
{(train_df['label'].value_counts() / len(train_df) * 100).round(2).to_string()}

Estatísticas de Texto:
  - Statement length (média):      {train_df['statement_length'].mean():.2f} palavras
  - Statement length (mediana):    {train_df['statement_length'].median():.2f} palavras
  - Justification length (média):  {train_df['justification_length'].mean():.2f} palavras
  - Justification length (mediana):{train_df['justification_length'].median():.2f} palavras

Distribuição de Partido Político (Top 5):
{train_df['party_affiliation'].value_counts().head().to_string()}
"""
        self.add_subsection("ANÁLISE EXPLORATÓRIA DOS DADOS", content)

    def log_feature_extraction(self, X_train_shape, X_val_shape, X_test_shape):
        """Registra informações sobre extração de features"""
        content = f"""
DIMENSÕES DAS FEATURES EXTRAÍDAS
--------------------------------

  - Training set:   {X_train_shape[0]} amostras × {X_train_shape[1]} features
  - Validation set: {X_val_shape[0]} amostras × {X_val_shape[1]} features
  - Test set:       {X_test_shape[0]} amostras × {X_test_shape[1]} features

TIPOS DE FEATURES IMPLEMENTADAS
-------------------------------

1. TF-IDF Features:
   - Statement TF-IDF (5000 features)
   - Justification TF-IDF (5000 features)
   - Subject TF-IDF (500 features)
   - Total: 10,500 features

2. Similarity Features:
   - Cosine similarity entre statement e justification
   - Jaccard similarity entre statement e justification

3. Metadata Features:
   - Party affiliation (codificado)
   - Speaker historical counts (5 features)
   - Total: ~6 features

4. Text Statistics:
   - Statement length, word count, avg word length
   - Justification length, word count, avg word length
   - Total: ~6 features

5. Shallow Knowledge Graph Features:
   - Entity overlap
   - Predicate overlap
   - Triplet counts
   - Total: 4 features

Total de features: {X_train_shape[1]}
"""
        self.add_subsection("EXTRAÇÃO DE FEATURES", content)

    def log_model_training_summary(self, results: Dict):
        """Registra resumo do treinamento dos modelos"""
        content = "\nRESULTADO DO TREINAMENTO DE MODELOS\n" + "-"*50 + "\n\n"

        if not results:
            content += "⚠ NENHUM MODELO FOI TREINADO COM SUCESSO\n"
        else:
            for model_name, metrics in results.items():
                content += f"\n{model_name}:\n"
                content += f"  Validação F1-Score:  {metrics['val_f1']:.4f}\n"
                content += f"  Validação Accuracy:  {metrics['val_accuracy']:.4f}\n"
                content += f"  Validação Precision: {metrics['val_precision']:.4f}\n"
                content += f"  Validação Recall:    {metrics['val_recall']:.4f}\n"
                content += f"  Tempo de treino:     {metrics['training_time']:.2f} segundos\n"
                content += f"  Memória utilizada:   {metrics['memory_used']:.2f} MB\n"

                if 'best_params' in metrics and metrics['best_params']:
                    content += f"  Melhores hiperparâmetros: {metrics['best_params']}\n"

            # Identifica melhor modelo
            best_model = max(results.items(), key=lambda x: x[1]['val_f1'])
            content += f"\n{'='*50}\n"
            content += f"MELHOR MODELO (Validação): {best_model[0]}\n"
            content += f"F1-Score: {best_model[1]['val_f1']:.4f}\n"
            content += f"{'='*50}\n"

        self.add_subsection("TREINAMENTO DOS MODELOS", content)

    def log_test_results(self, test_results: Dict):
        """Registra resultados no conjunto de teste"""
        content = "\nRESULTADOS NO CONJUNTO DE TESTE (FINAL)\n" + "-"*50 + "\n\n"

        if not test_results:
            content += "⚠ Nenhum resultado de teste disponível\n"
        else:
            # Tabela de resultados
            content += f"{'Modelo':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}\n"
            content += "-" * 70 + "\n"

            for model_name, metrics in test_results.items():
                content += f"{model_name:<20} "
                content += f"{metrics.get('accuracy', 0):.4f}     "
                content += f"{metrics.get('precision', 0):.4f}     "
                content += f"{metrics.get('recall', 0):.4f}     "
                content += f"{metrics.get('f1', 0):.4f}\n"

            # Melhor modelo no teste
            best_test_model = max(test_results.items(), key=lambda x: x[1].get('f1', 0))
            content += f"\n{'='*70}\n"
            content += f"MELHOR MODELO (Teste): {best_test_model[0]}\n"
            content += f"Accuracy:  {best_test_model[1].get('accuracy', 0):.4f}\n"
            content += f"Precision: {best_test_model[1].get('precision', 0):.4f}\n"
            content += f"Recall:    {best_test_model[1].get('recall', 0):.4f}\n"
            content += f"F1-Score:  {best_test_model[1].get('f1', 0):.4f}\n"
            content += f"{'='*70}\n"

            # Classification Report detalhado para melhor modelo
            if 'classification_report' in best_test_model[1]:
                content += f"\nRELATÓRIO DE CLASSIFICAÇÃO DETALHADO - {best_test_model[0]}\n"
                content += "-" * 70 + "\n"
                content += best_test_model[1]['classification_report']

        self.add_subsection("AVALIAÇÃO NO CONJUNTO DE TESTE", content)

    def log_ablation_study(self, ablation_results: Dict):
        """Registra resultados do estudo de ablação"""
        content = "\nESTUDO DE ABLAÇÃO - IMPORTÂNCIA DAS FEATURES\n" + "-"*50 + "\n\n"
        content += "Análise do impacto de diferentes grupos de features:\n\n"

        if ablation_results:
            content += f"{'Grupo de Features':<40} {'F1-Score':>10}\n"
            content += "-" * 60 + "\n"

            for feature_name, metrics in sorted(ablation_results.items(),
                                               key=lambda x: x[1].get('f1', 0),
                                               reverse=True):
                content += f"{feature_name:<40} {metrics.get('f1', 0):.4f}\n"

            content += "\n" + "="*60 + "\n"
            content += "INSIGHTS:\n"
            content += "- Features mais importantes são aquelas cujo F1-score é mais alto\n"
            content += "- A combinação de todas as features geralmente produz os melhores resultados\n"
        else:
            content += "⚠ Estudo de ablação não foi executado\n"

        self.add_subsection("ESTUDO DE ABLAÇÃO", content)

    def log_comparison_with_original(self, our_results: Dict, original_paper_results: Dict = None):
        """Compara resultados com o paper original"""
        content = "\nCOMPARAÇÃO COM O ESTUDO ORIGINAL\n" + "-"*50 + "\n\n"

        if original_paper_results is None:
            # Valores aproximados do paper original KGFakeNet (se disponíveis)
            content += "NOTA: Valores do paper original não foram fornecidos explicitamente.\n"
            content += "Esta é uma replicação com shallow learning approaches.\n\n"

        content += "NOSSOS RESULTADOS:\n"
        if our_results:
            best_model = max(our_results.items(), key=lambda x: x[1].get('f1', 0))
            content += f"  Melhor modelo: {best_model[0]}\n"
            content += f"  Accuracy:  {best_model[1].get('accuracy', 0):.4f}\n"
            content += f"  F1-Score:  {best_model[1].get('f1', 0):.4f}\n"

        self.add_subsection("COMPARAÇÃO COM ESTUDO ORIGINAL", content)

    def log_hyperparameters(self):
        """Registra as configurações de hiperparâmetros usadas"""
        from config import SVM_PARAMS, RF_PARAMS, XGB_PARAMS, LR_PARAMS, TFIDF_CONFIG

        content = """
CONFIGURAÇÕES DE HIPERPARÂMETROS
--------------------------------

TF-IDF Configuration:
"""
        for key, value in TFIDF_CONFIG.items():
            content += f"  {key}: {value}\n"

        content += f"\nSVM Hyperparameters Grid:\n"
        for key, value in SVM_PARAMS.items():
            content += f"  {key}: {value}\n"

        content += f"\nRandom Forest Hyperparameters Grid:\n"
        for key, value in RF_PARAMS.items():
            content += f"  {key}: {value}\n"

        content += f"\nXGBoost Hyperparameters Grid:\n"
        for key, value in XGB_PARAMS.items():
            content += f"  {key}: {value}\n"

        content += f"\nLogistic Regression Hyperparameters Grid:\n"
        for key, value in LR_PARAMS.items():
            content += f"  {key}: {value}\n"

        content += """
NOTA: Grid search com 3-fold cross-validation foi utilizado
para encontrar os melhores hiperparâmetros.
"""

        self.add_subsection("CONFIGURAÇÕES E HIPERPARÂMETROS", content)

    def log_execution_summary(self, total_time: float, phases_completed: List[str]):
        """Registra resumo final da execução"""
        minutes = int(total_time // 60)
        seconds = int(total_time % 60)
        hours = minutes // 60
        minutes = minutes % 60

        content = f"""
RESUMO DA EXECUÇÃO
-----------------

Tempo total: {hours}h {minutes}m {seconds}s

Fases completadas:
"""
        for i, phase in enumerate(phases_completed, 1):
            content += f"  {i}. {phase}\n"

        content += f"\nRelatório salvo em: {self.report_file}\n"
        content += "\n" + "="*100 + "\n"
        content += "FIM DO RELATÓRIO\n"
        content += "="*100 + "\n"

        self.add_section("SUMÁRIO FINAL", content)

    def get_report_path(self):
        """Retorna o caminho do arquivo de relatório"""
        return self.report_file

