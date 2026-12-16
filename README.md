# Anomaly Detection with a Dense Autoencoder (PyTorch)

A fully connected autoencoder that learns the normal shape of an AWS CloudWatch CPU-utilization series from the [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB), then flags windows it cannot reconstruct well.

## How it works

1. **Data.** `realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv` from NAB (included in `NAB/`), standardized with `StandardScaler`.
2. **Windows.** The series is cut into sliding windows of 48 points.
3. **Split.** Windows are split at random 70 / 15 / 15 into train, validation and test (seed 42).
4. **Model.** Encoder 48 → 64 → 8 and decoder 8 → 64 → 48, with ReLU, trained to reconstruct its input (MSE loss, Adam, learning rate 1e-3, 20 epochs).
5. **Threshold.** Per-window reconstruction error on the training set sets the threshold at mean + 3 standard deviations.
6. **Flagging.** Any test window above the threshold is flagged as an anomaly.

## Results

- Training and validation loss fall steadily over 20 epochs (validation MSE 0.44 at the end), with no sign of overfitting.
- On the test windows, the model flags about **3.5%** as anomalous.
- **The flags were not scored against ground truth.** The notebook compares predictions with an all-zero placeholder label, so the printed accuracy (0.965) and precision, recall and F1 (all 0) do not measure detection quality. NAB publishes labeled anomaly windows for this file, and scoring against them is the next step.

## Known limitations and next steps

- **Score against real labels.** Load NAB's labeled windows (`combined_windows.json`) and report precision, recall and the NAB score.
- **Split by time, not at random.** Overlapping windows split at random let near-identical windows appear in both train and test.
- **Fit the scaler on training data only,** and tune the threshold on validation (for example by maximizing F1 against labels).
- **Compare architectures.** LSTM and 1D-convolution autoencoders are natural extensions; this repository currently contains only the dense model.

## How to run

```bash
pip install torch scikit-learn pandas numpy matplotlib
jupyter notebook anomaly-detection-autoencoders.ipynb
```

The trained weights are saved in `ae_nab.pt`.
