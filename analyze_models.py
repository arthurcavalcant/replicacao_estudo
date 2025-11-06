"""
Model Analysis Utility - Analyze trained models interactively
"""

import pickle
import numpy as np
import pandas as pd
from config import *
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

class ModelAnalyzer:
    """Utility for analyzing trained models"""

    def __init__(self):
        self.models = {}
        self.X_test = None
        self.y_test = None

    def load_models(self):
        """Load all trained models"""
        print("Loading models...")
        model_files = {
            'SVM': 'svm_model.pkl',
            'RandomForest': 'randomforest_model.pkl',
            'LogisticRegression': 'logisticregression_model.pkl',
            'XGBoost': 'xgboost_model.pkl',
            'NaiveBayes': 'naivebayes_model.pkl'
        }

        for name, filename in model_files.items():
            path = os.path.join(MODELS_DIR, filename)
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    self.models[name] = pickle.load(f)
                print(f"  ✓ Loaded {name}")
            else:
                print(f"  ✗ {name} not found")

    def load_test_data(self):
        """Load test data"""
        print("\nLoading test data...")
        path = os.path.join(OUTPUT_DIR, 'test_features.pkl')
        with open(path, 'rb') as f:
            self.X_test, self.y_test = pickle.load(f)
        print(f"  Test samples: {len(self.y_test)}")

    def predict_single_model(self, model_name: str):
        """Get predictions from a single model"""
        if model_name not in self.models:
            print(f"Model {model_name} not found!")
            return None

        model = self.models[model_name]

        if model_name == 'NaiveBayes':
            X = self.X_test.toarray() if hasattr(self.X_test, 'toarray') else self.X_test
            X = np.abs(X)
            return model.predict(X)
        else:
            return model.predict(self.X_test)

    def compare_models_on_sample(self, sample_idx: int):
        """Compare how different models classify the same sample"""
        print(f"\n{'='*80}")
        print(f"Sample #{sample_idx} Analysis")
        print(f"{'='*80}")
        print(f"True label: {CLASS_LABELS[self.y_test[sample_idx]]}")
        print(f"\nModel predictions:")
        print("-"*80)

        predictions = {}
        for model_name in self.models.keys():
            pred = self.predict_single_model(model_name)
            if pred is not None:
                predictions[model_name] = CLASS_LABELS[pred[sample_idx]]
                correct = "✓" if pred[sample_idx] == self.y_test[sample_idx] else "✗"
                print(f"  {model_name:20s}: {predictions[model_name]:15s} {correct}")

        return predictions

    def analyze_disagreements(self):
        """Find samples where models disagree"""
        print(f"\n{'='*80}")
        print("Model Disagreement Analysis")
        print(f"{'='*80}")

        # Get all predictions
        all_preds = {}
        for model_name in self.models.keys():
            pred = self.predict_single_model(model_name)
            if pred is not None:
                all_preds[model_name] = pred

        # Find disagreements
        if len(all_preds) < 2:
            print("Need at least 2 models for disagreement analysis")
            return

        pred_matrix = np.array(list(all_preds.values()))

        # Count unique predictions per sample
        disagreements = []
        for i in range(pred_matrix.shape[1]):
            unique_preds = len(set(pred_matrix[:, i]))
            if unique_preds > 1:
                disagreements.append(i)

        print(f"\nTotal samples: {len(self.y_test)}")
        print(f"Samples with disagreement: {len(disagreements)} ({len(disagreements)/len(self.y_test)*100:.1f}%)")

        # Show some examples
        print(f"\nShowing first 5 disagreement cases:")
        for i, idx in enumerate(disagreements[:5]):
            print(f"\n  Case {i+1} (Sample #{idx}):")
            print(f"    True label: {CLASS_LABELS[self.y_test[idx]]}")
            for model_name, preds in all_preds.items():
                print(f"    {model_name:20s}: {CLASS_LABELS[preds[idx]]}")

    def analyze_per_class_performance(self):
        """Analyze performance per class for each model"""
        print(f"\n{'='*80}")
        print("Per-Class Performance Analysis")
        print(f"{'='*80}")

        for model_name in self.models.keys():
            y_pred = self.predict_single_model(model_name)
            if y_pred is None:
                continue

            print(f"\n{model_name}:")
            print("-"*80)
            report = classification_report(
                self.y_test, y_pred,
                target_names=CLASS_LABELS,
                digits=3
            )
            print(report)

    def plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        n_models = len(self.models)
        if n_models == 0:
            print("No models loaded!")
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        for idx, (model_name, model) in enumerate(self.models.items()):
            y_pred = self.predict_single_model(model_name)
            if y_pred is None:
                continue

            cm = confusion_matrix(self.y_test, y_pred)

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS,
                       ax=axes[idx])
            axes[idx].set_title(f'{model_name}', fontsize=12, fontweight='bold')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')

        # Hide unused subplots
        for idx in range(len(self.models), len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, 'all_confusion_matrices.png'),
                   dpi=300, bbox_inches='tight')
        print(f"\nConfusion matrices saved to {FIGURES_DIR}/all_confusion_matrices.png")
        plt.close()

    def find_hardest_samples(self, n: int = 10):
        """Find samples that all models get wrong"""
        print(f"\n{'='*80}")
        print(f"Finding {n} Hardest Samples")
        print(f"{'='*80}")

        # Get all predictions
        all_preds = {}
        for model_name in self.models.keys():
            pred = self.predict_single_model(model_name)
            if pred is not None:
                all_preds[model_name] = pred

        if len(all_preds) == 0:
            print("No model predictions available")
            return

        # Find samples where all models are wrong
        pred_matrix = np.array(list(all_preds.values()))
        correct_matrix = (pred_matrix == self.y_test)
        all_wrong = np.all(~correct_matrix, axis=0)

        wrong_indices = np.where(all_wrong)[0]

        print(f"\nSamples misclassified by ALL models: {len(wrong_indices)}")

        if len(wrong_indices) > 0:
            print(f"\nShowing first {min(n, len(wrong_indices))} hardest cases:")
            for i, idx in enumerate(wrong_indices[:n]):
                print(f"\n  Sample #{idx}:")
                print(f"    True label: {CLASS_LABELS[self.y_test[idx]]}")
                print(f"    Predictions:")
                for model_name, preds in all_preds.items():
                    print(f"      {model_name:20s}: {CLASS_LABELS[preds[idx]]}")

    def interactive_menu(self):
        """Interactive menu for model analysis"""
        while True:
            print(f"\n{'='*80}")
            print("MODEL ANALYSIS MENU")
            print(f"{'='*80}")
            print("1. Compare models on specific sample")
            print("2. Analyze model disagreements")
            print("3. Per-class performance analysis")
            print("4. Plot all confusion matrices")
            print("5. Find hardest samples")
            print("6. Exit")

            choice = input("\nEnter your choice (1-6): ").strip()

            if choice == '1':
                sample_idx = input("Enter sample index (0-{}): ".format(len(self.y_test)-1))
                try:
                    sample_idx = int(sample_idx)
                    if 0 <= sample_idx < len(self.y_test):
                        self.compare_models_on_sample(sample_idx)
                    else:
                        print("Invalid sample index!")
                except ValueError:
                    print("Please enter a valid number!")

            elif choice == '2':
                self.analyze_disagreements()

            elif choice == '3':
                self.analyze_per_class_performance()

            elif choice == '4':
                self.plot_confusion_matrices()

            elif choice == '5':
                n = input("How many samples to show? (default 10): ").strip()
                n = int(n) if n else 10
                self.find_hardest_samples(n)

            elif choice == '6':
                print("\nExiting...")
                break

            else:
                print("Invalid choice! Please enter 1-6.")


def main():
    print("="*80)
    print("MODEL ANALYSIS UTILITY")
    print("="*80)

    analyzer = ModelAnalyzer()
    analyzer.load_models()
    analyzer.load_test_data()

    if len(analyzer.models) == 0:
        print("\nNo models found! Please run training first.")
        print("Execute: python model_training.py")
        return

    print(f"\nLoaded {len(analyzer.models)} models successfully!")
    print("\nStarting interactive analysis...")

    analyzer.interactive_menu()

if __name__ == "__main__":
    main()

