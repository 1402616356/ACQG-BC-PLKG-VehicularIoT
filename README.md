# ACQG-BC-PLKG-VehicularIoT

This repository contains the official MATLAB implementation of the paper: 
**"A Bidirectional Cooperative Adaptive Quantization-Based Physical Layer Key Generation Scheme for Vehicular IoT"**.

## Features
- **Real CSI Data Processing**: Supports 1×1500 cell arrays (128 subcarriers × 32 antennas).
- **DPF-RS Module**: Decorrelation-Perturbation Fusion Random Source using K-L Transform.
- **ACQG-BC Module**: Adaptive quantization with dynamic guard band adjustment.
- **Performance Metrics**: Calculates KDR (Key Disagreement Rate), KGE (Key Generation Efficiency), and Normalized Entropy.

## Requirements
- MATLAB R2023a or later
- Statistics and Machine Learning Toolbox (for `ksdensity`)

## Usage
1. Place `RSF1_Car4_high_fencha_CSI.mat` in the root directory.
2. Run `main.m`.
3. Check the generated plots and console output for performance results.
