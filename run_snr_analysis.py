#!/usr/bin/env python3
"""
Pipeline de Análisis SNR
Ejecuta todo el análisis SNR de forma automatizada
"""

import os
import sys
import subprocess
import logging
import time
from pathlib import Path

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_command(command, description):
    """
    Ejecuta un comando y maneja errores
    
    Args:
        command (str): Comando a ejecutar
        description (str): Descripción del comando
    """
    logger.info(f"Ejecutando: {description}")
    logger.info(f"Comando: {command}")
    
    try:
        result = subprocess.run(
            command, 
            shell=True, 
            check=True, 
            capture_output=True, 
            text=True
        )
        logger.info(f"✅ {description} completado exitosamente")
        if result.stdout:
            logger.info(f"Output: {result.stdout.strip()}")
        return True
        
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Error en {description}: {e}")
        logger.error(f"Error output: {e.stderr}")
        return False

def check_output_files():
    """Verifica que todos los archivos de output se hayan generado"""
    output_dir = "results/snr_analysis"
    required_files = [
        "snr_performance.csv",
        "snr_performance.json", 
        "snr_vs_accuracy.png",
        "snr_summary.txt",
        "latex_table.txt"
    ]
    
    logger.info("Verificando archivos de output...")
    
    missing_files = []
    for file in required_files:
        file_path = os.path.join(output_dir, file)
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            logger.info(f"✅ {file} ({size} bytes)")
        else:
            logger.warning(f"❌ {file} no encontrado")
            missing_files.append(file)
    
    if missing_files:
        logger.warning(f"Archivos faltantes: {missing_files}")
        return False
    else:
        logger.info("✅ Todos los archivos de output generados correctamente")
        return True

def print_summary():
    """Imprime resumen final del análisis"""
    logger.info("\n" + "="*60)
    logger.info("🎯 RESUMEN DEL ANÁLISIS SNR")
    logger.info("="*60)
    
    # Leer resultados
    csv_path = "results/snr_analysis/snr_performance.csv"
    if os.path.exists(csv_path):
        import pandas as pd
        df = pd.read_csv(csv_path)
        valid_results = df[df['samples'] > 0]
        
        if len(valid_results) > 0:
            best_snr = valid_results.loc[valid_results['accuracy'].idxmax()]
            worst_snr = valid_results.loc[valid_results['accuracy'].idxmin()]
            
            logger.info(f"📊 Niveles SNR evaluados: {len(valid_results)}")
            logger.info(f"🏆 Mejor rendimiento: SNR {best_snr['snr_level']} dB (Accuracy: {best_snr['accuracy']:.4f})")
            logger.info(f"📉 Peor rendimiento: SNR {worst_snr['snr_level']} dB (Accuracy: {worst_snr['accuracy']:.4f})")
            logger.info(f"📈 Rango SNR: {valid_results['snr_level'].min()} a {valid_results['snr_level'].max()} dB")
            
            # Análisis de tendencia
            if len(valid_results) > 1:
                correlation = valid_results['snr_level'].corr(valid_results['accuracy'])
                logger.info(f"📊 Correlación SNR-Accuracy: {correlation:.4f}")
                
                if correlation > 0.5:
                    logger.info("📈 Tendencia positiva: Mejor SNR = Mejor rendimiento")
                elif correlation < -0.5:
                    logger.info("📉 Tendencia negativa: Mejor SNR = Peor rendimiento")
                else:
                    logger.info("📊 Sin tendencia clara")
    
    logger.info(f"📁 Resultados guardados en: results/snr_analysis/")
    logger.info(f"📊 Gráfico: snr_vs_accuracy.png")
    logger.info(f"📋 Reporte: snr_summary.txt")
    logger.info(f"📄 Tabla LaTeX: latex_table.txt")
    logger.info(f"📈 Datos CSV: snr_performance.csv")

def main():
    """Función principal del pipeline"""
    start_time = time.time()
    
    logger.info("🚀 INICIANDO PIPELINE DE ANÁLISIS SNR")
    logger.info("="*60)
    
    # Verificar estructura del proyecto
    required_dirs = ["scripts", "src", "results"]
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            logger.error(f"Directorio requerido no encontrado: {dir_name}")
            return False
    
    # Crear directorio de resultados SNR
    os.makedirs("results/snr_analysis", exist_ok=True)
    
    # STEP 1: Análisis de estructura SNR
    logger.info("\n📋 PASO 1: Análisis de estructura SNR")
    success = run_command(
        "python scripts/snr_structure_analysis.py",
        "Análisis de estructura SNR del dataset"
    )
    
    if not success:
        logger.error("❌ Falló el análisis de estructura SNR")
        return False
    
    # STEP 2: Evaluación de modelo por SNR
    logger.info("\n🤖 PASO 2: Evaluación de modelo por SNR")
    success = run_command(
        "python scripts/evaluate_model_snr.py",
        "Evaluación de modelo en diferentes niveles SNR"
    )
    
    if not success:
        logger.error("❌ Falló la evaluación SNR del modelo")
        return False
    
    # STEP 3: Verificación de outputs
    logger.info("\n✅ PASO 3: Verificación de archivos de output")
    if not check_output_files():
        logger.warning("⚠️ Algunos archivos de output no se generaron correctamente")
    
    # STEP 4: Reporte final
    logger.info("\n📊 PASO 4: Generando reporte final")
    print_summary()
    
    # Tiempo total
    total_time = time.time() - start_time
    logger.info(f"\n⏱️ Tiempo total de ejecución: {total_time:.2f} segundos")
    
    logger.info("\n🎉 PIPELINE SNR COMPLETADO EXITOSAMENTE!")
    logger.info("="*60)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 