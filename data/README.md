# Dati

I file in questa cartella non vengono versionati (vedi `.gitignore`). Per provare la pipeline senza scaricare nulla basta `--synthetic`: `src/dataset.py` genera un dataset sbilanciato con `sklearn.datasets.make_classification`.

I comandi vanno eseguiti dalla root del repository.

## Credit Card Fraud (default nei config)

Circa 285.000 transazioni, 0,17% di frodi (segnale). File da circa 150 MB.

```bash
curl -L -o data/creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

In alternativa, da [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (serve un account): estrai `creditcard.csv` in `data/`.

I config sono già impostati per questo file. La colonna `Time` viene esclusa e le righe duplicate rimosse, così la stessa transazione non può finire sia nel train sia nel test.

## HTRU2 Pulsar

Circa 17.900 candidati, 9% di pulsar (segnale), da [UCI](https://archive.ics.uci.edu/dataset/372/htru2).

```bash
curl -L -o data/htru2.zip https://archive.ics.uci.edu/static/public/372/htru2.zip
unzip data/htru2.zip HTRU_2.csv -d data/
```

Il file non ha intestazione, quindi nel config la sezione `data` va modificata così:

```yaml
data:
  path: data/HTRU_2.csv
  header: false
  target: 8
  drop_columns: []
```

## Un altro dataset

Serve un CSV con feature numeriche, nessun valore mancante e un target con valori 0 (fondo) e 1 (segnale).
