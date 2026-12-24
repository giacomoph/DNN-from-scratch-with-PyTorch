# tabular-dnn-lab

Studio di Deep Neural Network tabulari in PyTorch per la classificazione binaria sbilanciata, propedeutico all'analisi segnale contro fondo nella fisica delle alte energie. La rete viene costruita da zero, un passo alla volta.

## Stato attuale

- [x] Ambiente e dipendenze
- [x] Istruzioni per scaricare i dataset
- [ ] `train_minimal.py`: primo script di training (file creato, ancora vuoto)

## Struttura

```text
tabular-dnn-lab/
├── data/
│   └── README.md        # come scaricare i dataset (i CSV non sono versionati)
├── train_minimal.py     # script di training, da scrivere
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

## Versione precedente

Una pipeline completa (config YAML, metriche, figure, CI) è nella cronologia, al commit [`d395081`](https://github.com/giacomoph/tabular-dnn-lab/tree/d395081).
