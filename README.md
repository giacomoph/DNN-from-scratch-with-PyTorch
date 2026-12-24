# essential PyTorch DNN from scratch

Studio di Deep Neural Network tabulari in PyTorch per la classificazione binaria sbilanciata, propedeutico all'analisi segnale contro fondo nella fisica delle alte energie. La rete viene costruita da zero, un passo alla volta.

## Stato attuale

- [x] Ambiente e dipendenze
- [x] Istruzioni per scaricare i dataset
- [x] Definizione della rete e forward pass su dati casuali
- [x] Notebook di studio `train_minimal.ipynb`, con una sezione per fase
- [x] Loss function (`nn.BCELoss`), nel notebook
- [ ] Training loop
- [ ] Dati reali

## Struttura

```text
tabular-dnn-lab/
├── data/
│   └── README.md        # come scaricare i dataset (i CSV non sono versionati)
├── train_minimal.ipynb  # notebook di studio, su cui prosegue il lavoro
├── train_minimal.py     # versione script, ferma al forward pass
├── requirements.txt
└── README.md
```

## Installazione

```bash
# Senza GPU: build CPU di PyTorch, molto più leggera
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

Per i dati, vedi [`data/README.md`](data/README.md).

## Esecuzione

Apri `train_minimal.ipynb` in VS Code (o nel Codespace), scegli il kernel Python ed esegui le celle in ordine. In alternativa, la versione script:

```bash
python train_minimal.py
```

Entrambi generano 200 eventi casuali con 6 feature, li passano in una rete non ancora allenata (6 → 16 → 8 → 1, ReLU e sigmoide finale) e stampano le forme dei tensori e le prime 5 probabilità. Il notebook calcola anche la loss iniziale, attesa intorno a ln 2 ≈ 0.69, e la confronta con i due casi limite: predizioni tutte giuste e tutte sbagliate. Non serve scaricare dati. Senza un seed, i valori cambiano a ogni esecuzione.

## Versione precedente

Una pipeline completa (config YAML, metriche, figure, CI) è nella cronologia, al commit [`d395081`](https://github.com/giacomoph/tabular-dnn-lab/tree/d395081).
