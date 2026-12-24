# tabular-dnn-lab

Studio di Deep Neural Network tabulari in PyTorch per la classificazione binaria sbilanciata, propedeutico all'analisi segnale contro fondo nella fisica delle alte energie. La rete viene costruita da zero, un passo alla volta.

## Stato attuale

- [x] Ambiente e dipendenze
- [x] Istruzioni per scaricare i dataset
- [x] `train_minimal.py`: definizione della rete e forward pass su dati casuali
- [ ] Training: loss, ottimizzatore e ciclo sulle epoche
- [ ] Dati reali

## Struttura

```text
tabular-dnn-lab/
├── data/
│   └── README.md        # come scaricare i dataset (i CSV non sono versionati)
├── train_minimal.py     # rete minimale e prova di forward pass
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

```bash
python train_minimal.py
```

Lo script genera 200 eventi casuali con 6 feature, li passa in una rete non ancora allenata (6 → 16 → 8 → 1, ReLU e sigmoide finale) e stampa le forme dei tensori e le prime 5 probabilità. Non serve scaricare dati. Senza un seed, i valori cambiano a ogni esecuzione.

## Versione precedente

Una pipeline completa (config YAML, metriche, figure, CI) è nella cronologia, al commit [`d395081`](https://github.com/giacomoph/tabular-dnn-lab/tree/d395081).
