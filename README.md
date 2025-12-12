# Industrial Anomaly Detection — Notebooks + Datasets

This folder contains **6 primary notebooks** (3 architectures × 2 datasets) and **2 local dataset folders**:

- **Dataset 1 (CWRU Bearing)**: vibration `.mat` files in `data/raw/`
- **Dataset 2 (ECG Heartbeat)**: `.csv` files in `data2/`

## Datasets (local)

### `data/` — CWRU Bearing dataset (Dataset 1)
- **Path**: `Industrial-anomaly-detection/data/`
- **Raw files**: `Industrial-anomaly-detection/data/raw/*.mat`
- **Used by notebooks**:
  - `Architecture1_dataset1.ipynb`
  - `architecture2_dataset1.ipynb`
  - `architecture3_dataset1.ipynb`

### `data2/` — ECG Heartbeat Categorization (Dataset 2)
- **Path**: `Industrial-anomaly-detection/data2/`
- **Files included**:
  - `mitbih_train.csv`
  - `mitbih_test.csv`
  - `ptbdb_normal.csv`
  - `ptbdb_abnormal.csv`
- **Used by notebooks**:
  - `architecture1_dataset2.ipynb`
  - `architecture2_dataset2.ipynb`
  - `architecture3_dataset2.ipynb`

## Notebooks (the main 6)

### `Architecture1_dataset1.ipynb`
- **Description**: Dataset 1 (CWRU). Builds 32×32 patches from raw `.mat` signals, trains a **CNN (TensorFlow/Keras)**, then builds a **spiking SNN (PyTorch)** and transfers CNN weights before training/evaluation.
- **How to run**:
  1. Open the notebook.
  2. Confirm your working directory is `Industrial-anomaly-detection/` so `data/raw` resolves correctly.
  3. Run all cells **top-to-bottom**.

### `architecture1_dataset2.ipynb`
- **Description**: Dataset 2 (ECG). Loads ECG CSVs from `data2/` (auto-detects available dataset), reshapes signals to **32×32**, trains a **CNN (TensorFlow/Keras)**, and evaluates with metrics/confusion matrix.
- **How to run**:
  1. Open the notebook.
  2. Confirm `Industrial-anomaly-detection/data2/` contains the ECG CSV files.
  3. Run all cells **top-to-bottom**.

### `architecture2_dataset1.ipynb`
- **Description**: Dataset 1 (CWRU). Builds 32×32 patches from `data/raw`, trains a deeper **Enhanced CNN (TensorFlow/Keras)** (regularization + class weighting), and reports per-class performance and confusion matrix.
- **How to run**:
  1. Open the notebook.
  2. Confirm `data/raw/*.mat` exists.
  3. Run all cells **top-to-bottom**.

### `architecture2_dataset2.ipynb`
- **Description**: Dataset 2 (ECG). Loads `data2/` ECG CSVs, converts to 32×32 input, trains an **Enhanced Deep CNN (TensorFlow/Keras)** with callbacks (early stopping, LR reduction, checkpoint), then evaluates on the test split with detailed metrics.
- **How to run**:
  1. Open the notebook.
  2. Confirm `data2/` contains the ECG CSV files.
  3. Run all cells **top-to-bottom**.

### `architecture3_dataset1.ipynb`
- **Description**: Dataset 1 (CWRU). Pure **PyTorch** pipeline: creates 32×32 windows from CWRU raw signals, trains a **PyTorch ANN/CNN**, then trains a **PyTorch SNN** with surrogate gradients and evaluates (including ANN→SNN weight transfer).
- **How to run**:
  1. Open the notebook.
  2. Confirm `data/raw/*.mat` exists.
  3. Run all cells **top-to-bottom**.

### `architecture3_dataset2.ipynb`
- **Description**: Dataset 2 (ECG). **PyTorch** ECG pipeline (MIT-BIH): normalizes, pads/truncates, reshapes to 32×32, trains a **PyTorch ANN**, then trains a **PyTorch SNN** (surrogate gradient + rate coding) and evaluates.
- **How to run**:
  1. Open the notebook.
  2. Confirm `data2/mitbih_train.csv` and `data2/mitbih_test.csv` exist (or adjust the notebook to point to your `data2/` folder).
  3. Run all cells **top-to-bottom**.

## Running instructions (recommended)

### Option A — Run in Jupyter (recommended)
1. In a terminal, `cd` into:
   - `Industrial-anomaly-detection/`
2. Start Jupyter:
   - `jupyter notebook`
   - or `jupyter lab`
3. Open the target `.ipynb` and run cells **top-to-bottom**.

### Option B — Run in VS Code / Cursor
1. Open the `Industrial-anomaly-detection/` folder in the IDE.
2. Open a notebook and select a Python kernel.
3. Run cells **top-to-bottom**.

## Notes / common pitfalls
- **Relative paths**: The notebooks assume they are run with working directory set to `Industrial-anomaly-detection/` so `data/raw` and `data2/` are found.
- **Large/slow training**: Some notebooks train for multiple epochs; reduce epochs or batch size if needed.