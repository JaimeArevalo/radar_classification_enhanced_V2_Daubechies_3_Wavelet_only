#!/usr/bin/env python3
"""
SNR Structure Analysis Script
Analiza la estructura SNR del dataset HDF5 sin procesar señales completas
"""

import h5py
import numpy as np
import ast
import logging
from collections import defaultdict
import os
import json

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def analyze_snr_structure(dataset_path):
    """
    Analiza la estructura SNR del dataset HDF5
    
    Args:
        dataset_path (str): Ruta al archivo HDF5
        
    Returns:
        dict: Información de estructura SNR
    """
    logger.info(f"Analizando estructura SNR de: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset no encontrado: {dataset_path}")
    
    snr_info = {
        'total_keys': 0,
        'unique_snr_codes': set(),
        'snr_mapping': {},
        'modulation_snr_distribution': defaultdict(lambda: defaultdict(int)),
        'signal_type_snr_distribution': defaultdict(lambda: defaultdict(int))
    }
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            # Obtener todas las keys
            all_keys = list(f.keys())
            snr_info['total_keys'] = len(all_keys)
            logger.info(f"Total de keys encontradas: {len(all_keys)}")
            
            # Analizar cada key para extraer información SNR
            for key in all_keys:
                try:
                    # Las keys son strings que representan tuplas
                    if isinstance(key, str):
                        key_tuple = ast.literal_eval(key)
                    else:
                        key_tuple = key
                    
                    # Extraer componentes
                    modulation = key_tuple[0]
                    signal_type = key_tuple[1]
                    param1 = key_tuple[2]
                    snr_index_str = key_tuple[3]
                    
                    # Convertir el string del índice SNR a número
                    try:
                        snr_index = int(snr_index_str)
                    except ValueError:
                        # Si no es un número, saltar esta key
                        continue
                    
                    # Convertir índice SNR a valor real
                    snr_dB = -20 + (snr_index % 20) * 2
                    
                    # Registrar información
                    snr_info['unique_snr_codes'].add(snr_index)
                    snr_info['snr_mapping'][snr_index] = snr_dB
                    snr_info['modulation_snr_distribution'][modulation][snr_dB] += 1
                    snr_info['signal_type_snr_distribution'][signal_type][snr_dB] += 1
                    
                except Exception as e:
                    logger.warning(f"Error procesando key {key}: {e}")
                    continue
            
            # Convertir set a lista para JSON serialization
            snr_info['unique_snr_codes'] = sorted(list(snr_info['unique_snr_codes']))
            
            logger.info(f"Códigos SNR únicos encontrados: {len(snr_info['unique_snr_codes'])}")
            
            # Verificar que hay datos antes de calcular min/max
            if snr_info['snr_mapping']:
                logger.info(f"Rango SNR: {min(snr_info['snr_mapping'].values())} a {max(snr_info['snr_mapping'].values())} dB")
            else:
                logger.warning("No se encontraron códigos SNR válidos")
            
    except Exception as e:
        logger.error(f"Error analizando dataset: {e}")
        raise
    
    return snr_info

def create_snr_mapping():
    """
    Crea el mapeo completo de índices SNR a valores dB
    
    Returns:
        dict: Mapeo índice SNR -> valor dB
    """
    snr_mapping = {}
    for i in range(40):  # Asumiendo rango de 0-39
        snr_dB = -20 + (i % 20) * 2
        snr_mapping[i] = snr_dB
    return snr_mapping

def generate_snr_summary(snr_info, output_dir):
    """
    Genera reporte detallado de análisis SNR
    
    Args:
        snr_info (dict): Información de estructura SNR
        output_dir (str): Directorio de salida
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Crear reporte de texto
    summary_path = os.path.join(output_dir, 'snr_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("ANÁLISIS DE ESTRUCTURA SNR\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Total de keys analizadas: {snr_info['total_keys']}\n")
        f.write(f"Códigos SNR únicos: {len(snr_info['unique_snr_codes'])}\n")
        if snr_info['snr_mapping']:
            f.write(f"Rango SNR: {min(snr_info['snr_mapping'].values())} a {max(snr_info['snr_mapping'].values())} dB\n\n")
        else:
            f.write("Rango SNR: No disponible\n\n")
        
        f.write("MApeo SNR:\n")
        f.write("-" * 20 + "\n")
        for idx, snr_dB in sorted(snr_info['snr_mapping'].items()):
            f.write(f"Índice {idx:2d} -> {snr_dB:3d} dB\n")
        
        f.write("\nDistribución por Modulación:\n")
        f.write("-" * 30 + "\n")
        for modulation, snr_counts in snr_info['modulation_snr_distribution'].items():
            f.write(f"\n{modulation}:\n")
            for snr_dB, count in sorted(snr_counts.items()):
                f.write(f"  {snr_dB:3d} dB: {count:4d} muestras\n")
    
    # Guardar datos estructurados
    json_path = os.path.join(output_dir, 'snr_structure.json')
    with open(json_path, 'w') as f:
        json.dump(snr_info, f, indent=2, default=str)
    
    logger.info(f"Reporte guardado en: {summary_path}")
    logger.info(f"Datos JSON guardados en: {json_path}")

def main():
    """Función principal"""
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    output_dir = "results/snr_analysis"
    
    logger.info("Iniciando análisis de estructura SNR...")
    
    # Analizar estructura SNR
    snr_info = analyze_snr_structure(dataset_path)
    
    # Generar reporte
    generate_snr_summary(snr_info, output_dir)
    
    # Crear mapeo completo
    complete_mapping = create_snr_mapping()
    
    logger.info("Análisis de estructura SNR completado exitosamente!")
    logger.info(f"SNR levels disponibles: {len(complete_mapping)}")
    logger.info(f"Rango SNR teórico: {min(complete_mapping.values())} a {max(complete_mapping.values())} dB")

if __name__ == "__main__":
    main() 