# tabular-dnn-lab

Ablation study di DNN tabulari in PyTorch per classificazione binaria sbilanciata (segnale vs fondo).

## Regola permanente: verifica e sincronizzazione con GitHub

Dopo ogni modifica o gruppo di modifiche, in autonomia e senza chiedere conferma:

1. Verifica: `python main.py --config configs/baseline.yaml --synthetic` deve terminare senza errori. Se fallisce, correggi prima: non fare commit né push.
2. `git status`, per controllare che non stiano entrando dataset, checkpoint o segreti.
3. `git add .`
4. `git commit` in stile Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `ci:`, `chore:`).
5. Se sei su un branch temporaneo, fai il merge in `main`.
6. `git push origin main`

Se il push viene rifiutato perché il remote è più avanti: `git pull --rebase origin main`, ripeti la verifica, poi push. Mai `--force`.

Il repository è già collegato a `origin`: non eseguire `git init` né `gh auth login`.

## Comandi

- Esperimento: `python main.py --config configs/<nome>.yaml [--synthetic]`
- Confronto: `python compare.py`

## Invarianti da non rompere

- Nessun data leakage: `StandardScaler` e `pos_weight` si calcolano solo sul train set; le soglie di F1 e S/√B si scelgono solo sul validation set.
- Il modello restituisce logit: niente sigmoide in `DynamicMLP`, la loss è `BCEWithLogitsLoss`.
- I risultati di `--synthetic` hanno il suffisso `_synthetic`, così il test rapido non sovrascrive quelli su dati reali.
- A parità di config, ambiente e hardware i risultati sono identici: ogni nuova fonte di casualità deve dipendere da `seed` o `split_seed`.
- Le figure usano lo stile di `src/plots.py` e una palette colorblind-safe, e sono salvate in PNG (300 DPI) e PDF.
