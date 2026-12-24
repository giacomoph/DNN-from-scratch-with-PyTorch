# DNN from scratch with PyTorch

Una Deep Neural Network minimale in PyTorch per la classificazione binaria di dati tabulari, costruita un passo alla volta per capire cosa fa ogni pezzo: tensori, `nn.Module`, loss e training loop.

Il contesto è la separazione tra segnale (1) e fondo (0), come nelle analisi di fisica delle alte energie. Questa versione è volutamente essenziale e **farà da base per gli sviluppi futuri**.

## La rete

```text
6 feature → Linear(6, 16) → ReLU → Linear(16, 8) → ReLU → Linear(8, 1) → sigmoide → probabilità di segnale
```

| Layer | Ingresso → uscita | Parametri (pesi + bias) |
|---|---|---:|
| `fc1` | 6 → 16 | 96 + 16 = 112 |
| `fc2` | 16 → 8 | 128 + 8 = 136 |
| `fc3` | 8 → 1 | 8 + 1 = 9 |
| **Totale** | | **257** |

- **I layer lineari** combinano le feature con pesi e bias, che sono ciò che la rete impara.
- **Le ReLU** introducono la non linearità: senza, tre layer lineari in fila equivarrebbero a uno solo.
- **La sigmoide** trasforma l'ultimo numero (il logit) in un valore tra 0 e 1.
- **`input_dim`** è un parametro di `MyDNN`: la stessa rete si adatta a dati con un numero diverso di feature.

## La logica, passo per passo

1. **Dati.** `X` ha forma (200, 6): 200 eventi con 6 feature, estratti da una gaussiana. `y` ha forma (200, 1) e contiene le etichette 0 o 1.
2. **Forward pass.** `model(X)` restituisce una probabilità per evento, quindi un tensore (200, 1) come `y`.
3. **Loss.** `nn.BCELoss` misura quanto le probabilità sono lontane dalle etichette. Prima del training vale circa ln 2 ≈ 0.69, come rispondere sempre 0.5.
4. **Training loop.** Adam con learning rate 0.001, per 100 epoche sull'intero campione:

| Istruzione | Cosa fa |
|---|---|
| `optimizer.zero_grad()` | azzera i gradienti, che altrimenti si sommerebbero a quelli precedenti |
| `output = model(X)` | calcola le predizioni |
| `loss = criterion(output, y)` | misura l'errore |
| `loss.backward()` | calcola il gradiente della loss rispetto a ogni peso |
| `optimizer.step()` | aggiorna i pesi nella direzione che riduce la loss |

Nell'esecuzione salvata nel notebook la loss scende da 0.699 a 0.652 (epoca 90).

**Attenzione a come leggerla:** le etichette sono casuali e non dipendono da `X`. La loss che scende dimostra che il training funziona, non che la rete abbia imparato a distinguere segnale e fondo: sta memorizzando questi 200 eventi.

## File

| File | Contenuto |
|---|---|
| `train_minimal.ipynb` | il percorso completo, dai dati al training loop, con spiegazioni |
| `train_minimal.py` | versione script, fino al forward pass |
| `requirements.txt` | dipendenze |

## Esecuzione

```bash
# Senza GPU: build CPU di PyTorch, molto più leggera
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Apri `train_minimal.ipynb`, scegli il kernel Python ed esegui tutte le celle in ordine. Non servono dati esterni. Non c'è un seed, quindi i numeri cambiano a ogni esecuzione.

## Sviluppi futuri

- Dati con un segnale reale da imparare, divisi in train, validation e test per misurare l'overfitting.
- Classi sbilanciate: `BCEWithLogitsLoss` con `pos_weight`, togliendo la sigmoide dalla rete.
- Mini-batch, early stopping e regolarizzazione (dropout, batch normalization, weight decay).
- Metriche per la separazione segnale-fondo: ROC, precision-recall e significatività S/√B.
