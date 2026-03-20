# Radar Signal Classification Enhanced V2 - Daubechies 3 Wavelet Only

A deep learning-based radar signal classification system that uses Daubechies 3 wavelet features for robust signal classification. This project focuses on classifying different types of radar signals using only wavelet-based features, achieving high accuracy in signal classification tasks.

## Features

- **Wavelet-based Feature Extraction**: Uses Daubechies 3 wavelet decomposition for signal processing
- **Deep Learning Model**: Implements a neural network architecture optimized for radar signal classification
- **Comprehensive Signal Analysis**: Supports multiple radar signal types including:
  - AM signals (combined AM-DSB, AM-SSB, ASK)
  - BPSK SATCOM
  - FMCW Radar Altimeter
  - Various PULSED signals (Air-Ground-MTI, Airborne-detection, Airborne-range, Ground mapping)
- **Advanced Training Features**:
  - Cross-validation support
  - Class weight balancing
  - Early stopping
  - Learning rate reduction
- **Detailed Visualization**: Includes confusion matrices, training history, and signal examples
- **Robust Evaluation**: Comprehensive metrics and performance analysis

## Performance

The model achieves excellent classification performance:
- Overall accuracy: 96.42%
- Per-class F1-scores:
  - AM_combined: 95.65%
  - BPSK_SATCOM: 98.23%
  - FMCW_Radar Altimeter: 96.92%
  - PULSED_Air-Ground-MTI: 86.63%
  - PULSED_Airborne-detection: 99.70%
  - PULSED_Airborne-range: 99.86%
  - PULSED_Ground mapping: 99.87%

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/radar_classification_enhanced_V2_Daubechies_3_Wavelet_only.git
cd radar_classification_enhanced_V2_Daubechies_3_Wavelet_only
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Training

```bash
python main.py --train_dataset path/to/train_dataset.h5 --epochs 50 --batch_size 32
```

### Advanced Training with Cross-validation

```bash
python main.py --train_dataset path/to/train_dataset.h5 --cross_validation --cv_splits 5
```

### Additional Options

- `--test_dataset`: Path to test dataset (if not provided, will split train dataset)
- `--data_percentage`: Percentage of data to use (0.0 to 1.0)
- `--samples_per_class`: Number of samples per class
- `--combine_am`: Combine AM-related signals into one class
- `--no_class_weights`: Disable class weights
- `--no_early_stopping`: Disable early stopping

## Project Structure

```
radar_classification_enhanced_V2_Daubechies_3_Wavelet_only/
├── main.py                 # Main entry point
├── requirements.txt        # Project dependencies
├── logging.conf           # Logging configuration
├── src/
│   ├── data_loader.py     # Data loading and preprocessing
│   ├── model.py           # Neural network model
│   ├── train.py           # Training utilities
│   └── utils.py           # Visualization and utility functions
├── results/
│   ├── models/            # Saved models
│   ├── plots/             # Generated plots
│   └── logs/              # Training logs and metrics
└── Neural_model_architecture/
    └── ...                # Model architecture diagrams
```

## Signal Processing

The project uses Daubechies 3 wavelet decomposition for feature extraction:
1. Signal normalization
2. Wavelet decomposition (level 3)
3. Feature vector creation from wavelet coefficients

## Model Architecture

The neural network consists of:
- Input layer for wavelet features
- Two dense layers (128 and 64 neurons)
- Batch normalization and dropout for regularization
- Softmax output layer

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License

## Acknowledgments

- Thanks to all contributors and researchers in the field of radar signal processing
- Special thanks to the PyWavelets library for wavelet processing capabilities
