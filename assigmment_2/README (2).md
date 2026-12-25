# Assignment 2: Privacy-Preserving Federated Learning for ECG Classification

This project trains a 1D-CNN to classify ECG heartbeats as **Normal** or **Abnormal** (myocardial infarction) using **Federated Learning (FedAvg)**. The raw ECG signals never leave a simulated hospital (client). Only model weights are sent to the server.

It compares four setups:

| Model | Description |
|---|---|
| **FedAvg (IID)** | Clients have similar class mixes |
| **FedAvg (Non-IID)** | Clients have skewed class mixes and sizes (Dirichlet split) |
| **FedProx (Non-IID)** | FedAvg plus a proximal term that reduces client drift |
| **Centralized** | Upper-bound baseline trained on pooled data with the same epoch budget |

---

## Dataset

**PTB Diagnostic ECG Database** (beat-segmented version from Kaggle: *"ECG Heartbeat Categorization Dataset"*).

| File | Content | Label |
|---|---|---|
| `ptbdb_normal.csv` | Normal heartbeats | 0 |
| `ptbdb_abnormal.csv` | Abnormal heartbeats (myocardial infarction) | 1 |

- Each row is one heartbeat of 187 samples (zero-padded), followed by the label in the last column.
- The files have **no header row**, so they are loaded with `header=None`.
- Download: https://www.kaggle.com/datasets/shayanfazeli/heartbeat

---

## Project structure

```
.
├── assignment_2_federated_ecg.ipynb   # main notebook
├── ptbdb_normal.csv                   # dataset (download separately)
├── ptbdb_abnormal.csv                 # dataset (download separately)
└── README.md
```

---

## Requirements

- Python 3.9 or newer
- TensorFlow 2.x
- NumPy, pandas, scikit-learn, matplotlib, seaborn, Jupyter

Install with:

```bash
pip install tensorflow numpy pandas scikit-learn matplotlib seaborn jupyter
```

---

## How to run

1. Download `ptbdb_normal.csv` and `ptbdb_abnormal.csv` and place them in the same folder as the notebook.
2. Open the notebook:
   ```bash
   jupyter notebook assignment_2_federated_ecg.ipynb
   ```
3. Run **Kernel → Restart & Run All**.

The full run takes about 10–20 minutes on a CPU. All result tables are saved as CSV files in the same folder.

---

## Configuration

All settings are in the first code cell:

| Parameter | Default | Meaning |
|---|---|---|
| `NUM_CLIENTS` | 5 | Number of simulated clients (K) |
| `ROUNDS` | 20 | Communication rounds (R) |
| `LOCAL_EPOCHS` | 1 | Local epochs per round (E) |
| `CLIENT_FRACTION` | 0.8 | Fraction of clients selected each round (C) |
| `BATCH_SIZE` | 64 | Mini-batch size |
| `LEARNING_RATE` | 0.001 | Adam learning rate |
| `TEST_SIZE` | 0.20 | Share of data held out as the global test set |
| `LOCAL_VAL_SPLIT` | 0.20 | Share of each client's data used for local validation |
| `DIRICHLET_ALPHA` | 0.3 | Non-IID strength (smaller = more skewed) |
| `MIN_CLIENT_SIZE` | 100 | Minimum samples per Non-IID client |
| `FEDPROX_MU` | 0.01 | FedProx proximal term strength |
| `SEED` | 42 | Random seed for reproducibility |

---

## Method

### Phase A: Data preprocessing and federation setup
1. **Cleaning:** missing, infinite and duplicate rows are removed.
2. **Normalization:** each beat is z-score normalized. The zero padding is excluded from the mean and standard deviation and stays at 0.
3. **Global test set:** a stratified 20% split that no client ever sees.
4. **Client partitioning:**
   - **IID:** shuffled and split into equal shards.
   - **Non-IID:** a Dirichlet(α) label split, re-sampled until every client has at least `MIN_CLIENT_SIZE` samples.
5. **Local split:** each client's data is split 80/20 into local train and local validation sets.

### Phase B: Federated model
- **Model:** a lightweight 1D-CNN (Conv1D 32 → MaxPool → Conv1D 64 → MaxPool → Dense 64 → Dropout → Softmax, about 187k parameters).
- **FedAvg:** each round, `C × K` clients are randomly selected. Each one trains `E` local epochs starting from the global weights, and the server averages the weights in proportion to each client's local training size.
- **FedProx:** adds `(μ/2)·‖w − w_global‖²` to the local loss.
- **Centralized baseline:** the same model trained on all clients' pooled data for `ROUNDS × LOCAL_EPOCHS` epochs.

### Phase C: Evaluation
- Accuracy
- Precision, Recall and F1 (Macro and Weighted)
- Recall and F1 for each class
- ROC-AUC and PR-AUC
- A confusion matrix for each model
- Test accuracy, Macro F1 and loss for every communication round
- Mean local validation accuracy of the participating clients
- IID vs Non-IID performance gap and round-to-round stability

---

## Results

*Fill in this table from your own run (see `PTBDB_Model_Comparison.csv`).*

| Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Centralized (upper bound) | | | | | |
| FedAvg IID | | | | | |
| FedAvg Non-IID | | | | | |
| FedProx Non-IID | | | | | |

**Key findings** (to write after running):
- The IID vs Non-IID gap in Accuracy and Macro F1
- Whether the Non-IID training curves are less stable
- Whether FedProx improves on FedAvg for Non-IID data
- How close federated training gets to the centralized upper bound

---

## Output files

| File | Content |
|---|---|
| `PTBDB_Model_Comparison.csv` | Final test metrics for all models |
| `PTBDB_Gap_Analysis.csv` | IID vs Non-IID and centralized vs federated gaps |
| `PTBDB_IID_Clients.csv` | Class distribution of the IID clients |
| `PTBDB_NonIID_Clients.csv` | Class distribution of the Non-IID clients |
| `PTBDB_IID_History.csv` | Per-round metrics for FedAvg IID |
| `PTBDB_NonIID_History.csv` | Per-round metrics for FedAvg Non-IID |
| `PTBDB_FedProx_History.csv` | Per-round metrics for FedProx Non-IID |
| `PTBDB_Centralized_History.csv` | Per-epoch metrics for the centralized model |

---

## Limitations

- The Kaggle PTB file has no patient IDs, so beats from the same patient can appear in both the training and test sets. This can make results look better than they really are.
- Federated learning is simulated on a single machine. There is no real network communication.
- Model weights are sent in plain form, so this setup has no secure aggregation or differential privacy. Assignment 3 adds zero-knowledge proofs and oblivious transfer.
- Results come from a single random seed.

---

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017.
- Li et al., *Federated Optimization in Heterogeneous Networks* (FedProx), MLSys 2020.
- Bousseljot et al., *Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet*, Biomedizinische Technik, 1995.
- Kachuee et al., *ECG Heartbeat Classification: A Deep Transferable Representation*, IEEE ICHI 2018.
