import sys
import time
from datetime import datetime
import traceback
from report_logger import ReportLogger

# Inicializar logger de relatório global
report_logger = ReportLogger()

def run_phase_1():
    """Fase 1: Preparação e Pré-processamento de Dados"""

    report_logger.log_phase_start("1 - PREPARAÇÃO E PRÉ-PROCESSAMENTO DE DADOS")

    from data_preprocessing import DataPreprocessor

    preprocessor = DataPreprocessor()
    train_df, val_df, test_df = preprocessor.process_all()

    # Logar informações do dataset
    report_logger.log_dataset_info(train_df, val_df, test_df)

    print("\n✓ Fase 1 concluída com sucesso!")
    return True

def run_phase_2():
    """Fase 2: Extração de Features"""
    report_logger.log_phase_start("2 - EXTRAÇÃO DE FEATURES")

    import pandas as pd
    import pickle
    from config import OUTPUT_DIR, MODELS_DIR
    from feature_extraction import FeatureExtractor
    import os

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

    # Logar informações de extração de features
    report_logger.log_feature_extraction(X_train.shape, X_val.shape, X_test.shape)

    # Salvar features
    print("\nSalvando features...")
    pickle.dump((X_train, y_train), open(os.path.join(OUTPUT_DIR, 'train_features.pkl'), 'wb'))
    pickle.dump((X_val, y_val), open(os.path.join(OUTPUT_DIR, 'val_features.pkl'), 'wb'))
    pickle.dump((X_test, y_test), open(os.path.join(OUTPUT_DIR, 'test_features.pkl'), 'wb'))

    # Salvar extractor
    extractor.save(os.path.join(MODELS_DIR, 'feature_extractor.pkl'))

    print("\n✓ Fase 2 concluída com sucesso!")
    return True

def run_phase_3():
    """Fase 3: Treinamento e Avaliação de Modelos"""
    report_logger.log_phase_start("3 - TREINAMENTO E AVALIAÇÃO DE MODELOS")

    # Logar configuração de hiperparâmetros
    report_logger.log_hyperparameters()

    import pickle
    from config import OUTPUT_DIR
    from model_training import ShallowModelTrainer
    import os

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

    # Logar resultados do treinamento
    report_logger.log_model_training_summary(trainer.results)

    # Avaliar no conjunto de teste
    test_results = trainer.evaluate_on_test(X_test, y_test)

    # Logar resultados do teste
    report_logger.log_test_results(test_results)
    report_logger.log_comparison_with_original(test_results)

    # Visualizar resultados
    trainer.visualize_results(test_results)

    # Salvar tudo
    trainer.save_models()
    trainer.save_results(test_results)

    print("\n✓ Fase 3 concluída com sucesso!")
    return True

def main():
    """Execução do pipeline principal"""
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("="*80)
    print("ESTUDO DE REPLICAÇÃO KGFAKENET SHALLOW LEARNING")
    print("="*80)
    print(f"Iniciado em: {timestamp}")
    print("="*80)

    phases = [
        ("Fase 1: Pré-processamento de Dados", run_phase_1),
        ("Fase 2: Extração de Features", run_phase_2),
        ("Fase 3: Treinamento de Modelos", run_phase_3),
    ]

    completed_phases = []

    for phase_name, phase_func in phases:
        try:
            print(f"\n\nIniciando {phase_name}...")
            success = phase_func()
            if success:
                completed_phases.append(phase_name)
        except Exception as e:
            print(f"\n✗ Erro em {phase_name}:")
            print(f"  {str(e)}")
            traceback.print_exc()
            print(f"\nFases completadas: {completed_phases}")
            print(f"Falhou em: {phase_name}")

            # Logar erro no relatório
            elapsed_time = time.time() - start_time
            report_logger.log_execution_summary(elapsed_time, completed_phases)
            print(f"\n⚠ Relatório parcial salvo em: {report_logger.get_report_path()}")
            sys.exit(1)

    # Resumo final
    elapsed_time = time.time() - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)

    # Logar resumo final de execução
    report_logger.log_execution_summary(elapsed_time, completed_phases)

    print("\n" + "="*80)
    print("ESTUDO DE REPLICAÇÃO CONCLUÍDO COM SUCESSO!")
    print("="*80)
    print(f"Tempo total de execução: {minutes} minutos {seconds} segundos")
    print(f"\n📄 Relatório completo salvo em: {report_logger.get_report_path()}")
    print("="*80)
    print(f"\nTodas as {len(completed_phases)} fases completadas:")
    for i, phase in enumerate(completed_phases, 1):
        print(f"  {i}. ✓ {phase}")

    print("\n" + "="*80)
    print("ARQUIVOS DE SAÍDA:")
    print("="*80)
    print("  - outputs/: Dados processados e features")
    print("  - models/: Modelos treinados")
    print("  - figures/: Visualizações")
    print("  - outputs/results_summary.txt: Performance dos modelos")
    print("  - outputs/final_report.txt: Análise abrangente")
    print("="*80)

if __name__ == "__main__":
    main()

