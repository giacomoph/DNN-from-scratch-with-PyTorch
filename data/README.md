# Dati

I CSV in questa cartella non vengono versionati (vedi `.gitignore`). I comandi vanno eseguiti dalla root del repository.

## Credit Card Fraud

Circa 285.000 transazioni, 0,17% di frodi (segnale). File da circa 150 MB, target nella colonna `Class`.

```bash
curl -L -o data/creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

In alternativa, da [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (serve un account).

Contiene righe duplicate: vanno rimosse prima dello split, altrimenti la stessa transazione può finire sia nel train sia nel test. Se escludi la colonna `Time`, cerca i duplicati dopo averla tolta.

## HTRU2 Pulsar

Circa 17.900 candidati, 9% di pulsar (segnale), da [UCI](https://archive.ics.uci.edu/dataset/372/htru2).

```bash
curl -L -o data/htru2.zip https://archive.ics.uci.edu/static/public/372/htru2.zip
unzip data/htru2.zip HTRU_2.csv -d data/
```

Il file non ha intestazione (`pd.read_csv(..., header=None)`): le colonne 0-7 sono le feature, la 8 è il target.
