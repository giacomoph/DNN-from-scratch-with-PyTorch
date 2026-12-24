# tabular-dnn-lab

[![CI](https://github.com/giacomoph/tabular-dnn-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/giacomoph/tabular-dnn-lab/actions/workflows/ci.yml)

Studi sistematici (ablation study) su Deep Neural Network tabulari in PyTorch per la classificazione binaria sbilanciata. Il progetto è propedeutico all'analisi segnale contro fondo nella fisica delle alte energie: oltre alle metriche standard calcola la significatività S/√B e produce figure in stile paper.

## Avvio rapido

```bash
pip install -r requirements.txt

# Test sintetico: nessun dato da scaricare, meno di un minuto su CPU
python main.py --config configs/baseline.yaml --synthetic
```

Senza GPU conviene installare prima la build CPU di PyTorch, molto più leggera:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Per i dati reali, segui [`data/README.md`](data/README.md) e poi:

```bash
python main.py --config configs/baseline.yaml
python main.py --config configs/deep_overfit.yaml
python main.py --config configs/regularized.yaml
python compare.py
```

Su Credit Card le reti profonde con `batch_size: 256` sono lente su CPU: aumenta il batch (es. 2048) o usa una GPU.

## Struttura

```text
tabular-dnn-lab/
├── configs/              # un file YAML per esperimento
│   ├── baseline.yaml
│   ├── deep_overfit.yaml
│   └── regularized.yaml
├── data/                 # dataset (non versionati) e istruzioni per scaricarli
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_results.ipynb
├── results/
│   ├── checkpoints/      # miglior modello per esperimento (non versionato)
│   ├── figures/          # PNG a 300 DPI e PDF
│   ├── metrics/          # un JSON per esperimento
│   └── comparison.md     # tabella generata da compare.py
├── src/
│   ├── dataset.py        # caricamento, split stratificato, scaling, DataLoader
│   ├── model.py          # DynamicMLP
│   ├── train.py          # training loop, early stopping, seed
│   ├── metrics.py        # ROC-AUC, PR-AUC, F1, significatività
│   └── plots.py          # figure
├── main.py               # esegue un esperimento
├── compare.py            # confronta gli esperimenti
└── requirements.txt
```

## Esperimenti

| Config | Architettura | Regolarizzazione | Domanda |
|---|---|---|---|
| `baseline` | 64-32 | early stopping | Quanto si ottiene con una rete piccola? |
| `deep_overfit` | 512-512-256-128 | nessuna, si valutano i pesi dell'ultima epoca | Come si manifesta l'overfitting? |
| `regularized` | 512-512-256-128 | dropout, batch norm, weight decay, early stopping | Quanto recupera la regolarizzazione? |

Per un nuovo studio, copia un config, cambia **un solo fattore** e lancia `main.py`: il nome del file diventa il nome dell'esperimento. `seed` controlla pesi e shuffling, `split_seed` la divisione dei dati: variando solo il primo si stima quanto una differenza dipenda dall'inizializzazione.

### Risultati sul dataset sintetico

Un solo seed, soglie scelte sul validation set. Il test set ha 219 eventi di segnale: piccole differenze tra esperimenti possono essere fluttuazioni statistiche.

| Esperimento | Parametri | Epoca migliore / totali | ROC-AUC train | ROC-AUC test | PR-AUC test | F1 test | S/√B test | Z Asimov test | S | B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regularized_synthetic | 439169 | 17 / 32 | 0.9885 | 0.9320 | 0.8013 | 0.7601 | 36.25 | 21.29 | 145 | 16 |
| baseline_synthetic | 3457 | 28 / 38 | 0.9709 | 0.9256 | 0.7728 | 0.7115 | 32.26 | 19.68 | 133 | 17 |
| deep_overfit_synthetic | 437761 | 4 / 40 | 1.0000 | 0.9115 | 0.7490 | 0.7316 | 39.80 | 21.67 | 132 | 11 |

### Risultati su dati reali

Da compilare con l'output di `python compare.py`.

| Esperimento | Dataset | Modifica rispetto alla baseline | ROC-AUC test | PR-AUC test | F1 test | S/√B test | Note |
|---|---|---|---:|---:|---:|---:|---|
| | | | | | | | |

## Figure

| Overfitting (`deep_overfit`) | Regolarizzazione (`regularized`) |
|---|---|
| ![Loss, deep_overfit](results/figures/deep_overfit_synthetic_loss.png) | ![Loss, regularized](results/figures/regularized_synthetic_loss.png) |
| ![Score, deep_overfit](results/figures/deep_overfit_synthetic_scores.png) | ![Score, regularized](results/figures/regularized_synthetic_scores.png) |

| ROC, asse x logaritmico | Precision-Recall |
|---|---|
| ![ROC comparativa](results/figures/compare_synthetic_roc_log.png) | ![PR comparativa](results/figures/compare_synthetic_pr.png) |

Nell'istogramma degli score le barre sono il train e i punti il test, con errore poissoniano √N; ogni distribuzione è normalizzata ad area unitaria. Punti sistematicamente fuori dalle barre indicano overfitting.

## Note metodologiche

- **Nessun leakage.** Scaler e `pos_weight` sono calcolati solo sul train set, le soglie di taglio solo sul validation set.
- **Significatività.** S e B sono conteggi del campione, non rese attese a una data luminosità: Z serve a confrontare modelli sullo stesso split, non è una sensibilità fisica. S/√B vale solo per S ≪ B. Con tagli stretti questa condizione non è soddisfatta (nella tabella sopra S > B), quindi va guardata anche la Z di Asimov, √(2[(S+B) ln(1+S/B) − S]).
- **Score.** Con `pos_weight` diverso da 1 lo score non è una probabilità calibrata: conta l'ordinamento degli eventi.
- **Loss.** La `train_loss` è ricalcolata a fine epoca con dropout disattivato, per essere confrontabile con la `val_loss`.
- **Riproducibilità.** Stesso config, stesso ambiente e stesso hardware danno risultati identici. Tra hardware o versioni di PyTorch diverse sono possibili piccole differenze numeriche.
- **`--synthetic`.** I risultati hanno il suffisso `_synthetic` e non sovrascrivono quelli su dati reali.
