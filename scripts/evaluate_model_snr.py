#!/usr/bin/env python3
"""
SNR Model Evaluator
Evalúa el rendimiento del modelo en diferentes niveles SNR
"""

import os
import sys
import numpy as np
import pandas as pd
import json
import logging
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
import warnings
warnings.filterwarnings('ignore')

# Agregar src al path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import DataLoader

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SNREvaluator:
    def __init__(self, model_path, dataset_path, output_dir):
        """
        Inicializa el evaluador SNR
        
        Args:
            model_path (str): Ruta al modelo Keras entrenado
            dataset_path (str): Ruta al dataset HDF5
            output_dir (str): Directorio de salida para resultados
        """
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        
        # Crear directorio de salida
        os.makedirs(output_dir, exist_ok=True)
        
        # Cargar modelo
        self.model = self._load_model()
        
        # Inicializar DataLoader
        self.data_loader = DataLoader(
            train_dataset_path=dataset_path,
            samples_per_class=100,  # Reducido para velocidad
            combine_am=True,
            random_state=42
        )
        
        # Niveles SNR a evaluar
        self.snr_levels = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
        
        # Resultados
        self.results = []
        
        logger.info(f"SNR Evaluator inicializado")
        logger.info(f"Modelo: {model_path}")
        logger.info(f"Dataset: {dataset_path}")
        logger.info(f"Niveles SNR a evaluar: {len(self.snr_levels)}")
    
    def _load_model(self):
        """Carga el modelo Keras"""
        try:
            # Intentar cargar modelo completo
            try:
                model = keras.models.load_model(self.model_path, compile=False)
                logger.info(f"Modelo cargado exitosamente: {self.model_path}")
                return model
            except Exception as e1:
                logger.warning(f"Error cargando modelo completo: {e1}")
                
                # Intentar con custom_objects
                try:
                    model = keras.models.load_model(self.model_path, compile=False, custom_objects={})
                    logger.info(f"Modelo cargado con custom_objects: {self.model_path}")
                    return model
                except Exception as e2:
                    logger.warning(f"Error con custom_objects: {e2}")
                    
                    # Intentar cargar solo los pesos
                    try:
                        from tensorflow.keras.models import Sequential
                        from tensorflow.keras.layers import Dense, Dropout
                        
                        # Recrear arquitectura del modelo (basada en report.txt)
                        model = Sequential([
                            Dense(128, activation='relu', input_shape=(58,)),
                            Dropout(0.3),
                            Dense(64, activation='relu'),
                            Dropout(0.3),
                            Dense(32, activation='relu'),
                            Dense(10, activation='softmax')
                        ])
                        model.load_weights(self.model_path)
                        logger.info(f"Modelo recreado y pesos cargados: {self.model_path}")
                        return model
                    except Exception as e3:
                        logger.error(f"Error cargando pesos: {e3}")
                        raise Exception(f"No se pudo cargar el modelo: {e1}, {e2}, {e3}")
                        
        except Exception as e:
            logger.error(f"Error final cargando modelo: {e}")
            raise
    
    def evaluate_snr_level(self, snr_level, max_samples_per_class=50):
        """
        Evalúa el modelo en un nivel SNR específico
        
        Args:
            snr_level (int): Nivel SNR en dB
            max_samples_per_class (int): Máximo muestras por clase
            
        Returns:
            dict: Métricas de rendimiento
        """
        logger.info(f"Evaluando SNR {snr_level} dB...")
        
        try:
            # Cargar datos para SNR específico
            X, y = self.data_loader.load_data_by_snr(snr_level, max_samples_per_class)
            
            if len(X) == 0:
                logger.warning(f"No hay datos disponibles para SNR {snr_level} dB")
                return {
                    'snr_level': snr_level,
                    'accuracy': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1_score': 0.0,
                    'loss': float('inf'),
                    'samples': 0,
                    'classes': 0,
                    'error': 'No data available'
                }
            
            # Preparar datos
            if not hasattr(self.data_loader.label_encoder, 'classes_'):
                # Si el encoder no está entrenado, entrenarlo
                self.data_loader.label_encoder.fit(y)
            
            # Codificar labels
            y_encoded = self.data_loader.label_encoder.transform(y)
            
            # Evaluar modelo
            try:
                loss, accuracy = self.model.evaluate(X, y_encoded, verbose=0)
            except Exception as e:
                logger.warning(f"Error en model.evaluate para SNR {snr_level}: {e}")
                # Fallback: calcular accuracy manualmente
                predictions = self.model.predict(X, verbose=0)
                y_pred = np.argmax(predictions, axis=1)
                accuracy = accuracy_score(y_encoded, y_pred)
                loss = float('inf')  # No disponible
            
            # Calcular métricas adicionales
            predictions = self.model.predict(X, verbose=0)
            y_pred = np.argmax(predictions, axis=1)
            
            # Calcular precision, recall, f1
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_encoded, y_pred, average='weighted', zero_division=0
            )
            
            # Métricas específicas para AM signals
            am_metrics = self._calculate_am_metrics(y, y_pred, y_encoded)
            
            result = {
                'snr_level': snr_level,
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'loss': float(loss) if loss != float('inf') else None,
                'samples': len(X),
                'classes': len(np.unique(y)),
                'am_accuracy': am_metrics['am_accuracy'],
                'am_precision': am_metrics['am_precision'],
                'am_recall': am_metrics['am_recall'],
                'am_f1': am_metrics['am_f1']
            }
            
            logger.info(f"SNR {snr_level} dB: Accuracy={accuracy:.4f}, Samples={len(X)}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error evaluando SNR {snr_level}: {e}")
            return {
                'snr_level': snr_level,
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'loss': None,
                'samples': 0,
                'classes': 0,
                'error': str(e)
            }
    
    def _calculate_am_metrics(self, y_true_labels, y_pred_indices, y_true_encoded):
        """
        Calcula métricas específicas para señales AM
        
        Args:
            y_true_labels (array): Labels originales
            y_pred_indices (array): Predicciones como índices
            y_true_encoded (array): Labels codificados
            
        Returns:
            dict: Métricas AM
        """
        try:
            # Encontrar índices de señales AM
            am_indices = np.where(y_true_labels == 'AM_combined')[0]
            
            if len(am_indices) == 0:
                return {
                    'am_accuracy': 0.0,
                    'am_precision': 0.0,
                    'am_recall': 0.0,
                    'am_f1': 0.0
                }
            
            # Filtrar predicciones y labels para AM
            y_am_true = y_true_encoded[am_indices]
            y_am_pred = y_pred_indices[am_indices]
            
            # Calcular métricas
            am_accuracy = accuracy_score(y_am_true, y_am_pred)
            am_precision, am_recall, am_f1, _ = precision_recall_fscore_support(
                y_am_true, y_am_pred, average='binary', zero_division=0
            )
            
            return {
                'am_accuracy': float(am_accuracy),
                'am_precision': float(am_precision),
                'am_recall': float(am_recall),
                'am_f1': float(am_f1)
            }
            
        except Exception as e:
            logger.warning(f"Error calculando métricas AM: {e}")
            return {
                'am_accuracy': 0.0,
                'am_precision': 0.0,
                'am_recall': 0.0,
                'am_f1': 0.0
            }
    
    def evaluate_all_snr_levels(self):
        """Evalúa todos los niveles SNR"""
        logger.info("Iniciando evaluación en todos los niveles SNR...")
        
        for snr_level in self.snr_levels:
            result = self.evaluate_snr_level(snr_level)
            self.results.append(result)
        
        # Guardar resultados
        self._save_results()
        
        # Generar visualizaciones
        self._generate_plots()
        
        # Generar reporte
        self._generate_report()
        
        logger.info("Evaluación SNR completada!")
    
    def _save_results(self):
        """Guarda los resultados en CSV y JSON"""
        # DataFrame
        df = pd.DataFrame(self.results)
        
        # CSV
        csv_path = os.path.join(self.output_dir, 'snr_performance.csv')
        df.to_csv(csv_path, index=False)
        logger.info(f"Resultados CSV guardados en: {csv_path}")
        
        # JSON
        json_path = os.path.join(self.output_dir, 'snr_performance.json')
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"Resultados JSON guardados en: {json_path}")
    
    def _generate_plots(self):
        """Genera visualizaciones de rendimiento SNR"""
        df = pd.DataFrame(self.results)
        
        # Filtrar resultados válidos
        valid_results = df[df['samples'] > 0].copy()
        
        if len(valid_results) == 0:
            logger.warning("No hay resultados válidos para graficar")
            return
        
        # Configurar estilo
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Rendimiento del Modelo por Nivel SNR', fontsize=16, fontweight='bold')
        
        # 1. Accuracy vs SNR
        ax1 = axes[0, 0]
        ax1.plot(valid_results['snr_level'], valid_results['accuracy'], 
                marker='o', linewidth=2, markersize=8, color='#2E86AB')
        ax1.set_xlabel('SNR (dB)')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Accuracy vs SNR')
        ax1.grid(True, alpha=0.3)
        
        # 2. Métricas generales vs SNR
        ax2 = axes[0, 1]
        ax2.plot(valid_results['snr_level'], valid_results['precision'], 
                marker='s', label='Precision', linewidth=2)
        ax2.plot(valid_results['snr_level'], valid_results['recall'], 
                marker='^', label='Recall', linewidth=2)
        ax2.plot(valid_results['snr_level'], valid_results['f1_score'], 
                marker='d', label='F1-Score', linewidth=2)
        ax2.set_xlabel('SNR (dB)')
        ax2.set_ylabel('Score')
        ax2.set_title('Métricas Generales vs SNR')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Métricas AM vs SNR
        ax3 = axes[1, 0]
        ax3.plot(valid_results['snr_level'], valid_results['am_accuracy'], 
                marker='o', label='AM Accuracy', linewidth=2, color='#A23B72')
        ax3.plot(valid_results['snr_level'], valid_results['am_precision'], 
                marker='s', label='AM Precision', linewidth=2, color='#F18F01')
        ax3.plot(valid_results['snr_level'], valid_results['am_recall'], 
                marker='^', label='AM Recall', linewidth=2, color='#C73E1D')
        ax3.set_xlabel('SNR (dB)')
        ax3.set_ylabel('Score')
        ax3.set_title('Métricas AM vs SNR')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Número de muestras vs SNR
        ax4 = axes[1, 1]
        ax4.bar(valid_results['snr_level'], valid_results['samples'], 
               color='#2E86AB', alpha=0.7)
        ax4.set_xlabel('SNR (dB)')
        ax4.set_ylabel('Número de Muestras')
        ax4.set_title('Distribución de Muestras por SNR')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Guardar gráfico
        plot_path = os.path.join(self.output_dir, 'snr_vs_accuracy.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Gráfico guardado en: {plot_path}")
    
    def _generate_report(self):
        """Genera reporte detallado"""
        df = pd.DataFrame(self.results)
        valid_results = df[df['samples'] > 0].copy()
        
        report_path = os.path.join(self.output_dir, 'snr_summary.txt')
        
        with open(report_path, 'w') as f:
            f.write("REPORTE DE EVALUACIÓN SNR\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Modelo evaluado: {self.model_path}\n")
            f.write(f"Dataset: {self.dataset_path}\n")
            f.write(f"Total de niveles SNR evaluados: {len(self.snr_levels)}\n")
            f.write(f"Niveles SNR con datos: {len(valid_results)}\n\n")
            
            # Mejor y peor rendimiento
            if len(valid_results) > 0:
                best_snr = valid_results.loc[valid_results['accuracy'].idxmax()]
                worst_snr = valid_results.loc[valid_results['accuracy'].idxmin()]
                
                f.write("MEJOR RENDIMIENTO:\n")
                f.write(f"  SNR: {best_snr['snr_level']} dB\n")
                f.write(f"  Accuracy: {best_snr['accuracy']:.4f}\n")
                f.write(f"  Precision: {best_snr['precision']:.4f}\n")
                f.write(f"  Recall: {best_snr['recall']:.4f}\n")
                f.write(f"  F1-Score: {best_snr['f1_score']:.4f}\n\n")
                
                f.write("PEOR RENDIMIENTO:\n")
                f.write(f"  SNR: {worst_snr['snr_level']} dB\n")
                f.write(f"  Accuracy: {worst_snr['accuracy']:.4f}\n")
                f.write(f"  Precision: {worst_snr['precision']:.4f}\n")
                f.write(f"  Recall: {worst_snr['recall']:.4f}\n")
                f.write(f"  F1-Score: {worst_snr['f1_score']:.4f}\n\n")
            
            # Tabla de resultados
            f.write("RESULTADOS DETALLADOS:\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'SNR (dB)':<8} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Muestras':<10}\n")
            f.write("-" * 80 + "\n")
            
            for _, row in valid_results.iterrows():
                f.write(f"{row['snr_level']:<8} {row['accuracy']:<10.4f} {row['precision']:<10.4f} "
                       f"{row['recall']:<10.4f} {row['f1_score']:<10.4f} {row['samples']:<10}\n")
        
        logger.info(f"Reporte guardado en: {report_path}")
        
        # Generar tabla LaTeX
        self._generate_latex_table(valid_results)
    
    def _generate_latex_table(self, valid_results):
        """Genera tabla LaTeX para paper"""
        latex_path = os.path.join(self.output_dir, 'latex_table.txt')
        
        with open(latex_path, 'w') as f:
            f.write("% Tabla LaTeX para paper - Rendimiento por SNR\n")
            f.write("\\begin{table}[htbp]\n")
            f.write("\\centering\n")
            f.write("\\caption{Rendimiento del modelo por nivel SNR}\n")
            f.write("\\label{tab:snr_performance}\n")
            f.write("\\begin{tabular}{cccccc}\n")
            f.write("\\hline\n")
            f.write("SNR (dB) & Accuracy & Precision & Recall & F1-Score & Muestras \\\\\n")
            f.write("\\hline\n")
            
            for _, row in valid_results.iterrows():
                f.write(f"{row['snr_level']} & {row['accuracy']:.4f} & {row['precision']:.4f} & "
                       f"{row['recall']:.4f} & {row['f1_score']:.4f} & {row['samples']} \\\\\n")
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        logger.info(f"Tabla LaTeX guardada en: {latex_path}")

def main():
    """Función principal"""
    model_path = "results/models/best_model.h5"
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    output_dir = "results/snr_analysis"
    
    logger.info("Iniciando evaluación SNR...")
    
    # Verificar que el modelo existe
    if not os.path.exists(model_path):
        logger.error(f"Modelo no encontrado: {model_path}")
        return
    
    # Crear evaluador
    evaluator = SNREvaluator(model_path, dataset_path, output_dir)
    
    # Ejecutar evaluación
    evaluator.evaluate_all_snr_levels()
    
    logger.info("Evaluación SNR completada exitosamente!")

if __name__ == "__main__":
    main() 