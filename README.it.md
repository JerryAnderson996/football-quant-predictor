# Football Quant Predictor — Guida Completa in Italiano

> 🌐 Lingua / Language: [English](README.md) | **Italiano**

Applicazione **production-grade** in Python per la **predizione statistica probabilistica delle partite di calcio** (focus iniziale su **Serie A**, architettura già pronta per la **UEFA Champions League**) e l'individuazione di **Value Bet** tramite confronto multi-bookmaker.

> **Principio guida:** l'obiettivo NON è "indovinare il segno" (massimizzare l'accuracy), ma **stimare probabilità calibrate** (minimizzare *Log-Loss* e *Brier Score*) in modo che Expected Value ($EV$), Closing Line Value ($CLV$) e gestione del bankroll con **Fractional Kelly** siano matematicamente solidi.

---

## 1. Come funziona il progetto (spiegato semplice)

Il sistema segue un'architettura **Medallion (Bronze → Silver → Gold)**, la stessa usata nei team di data engineering professionali:

```text
Fonti Reali:
• football-data.co.uk (7 stagioni Serie A incl. 26/27 live + HxG/AxG + quote Pinnacle/Max/B365)
• ESPN Public Soccer API (calendario Coppe Europee/Coppa Italia + prossime partite & quote live)
• API-Football v3 (opzionale, free tier: infortuni, squalifiche, formazioni ufficiali)
• The Odds API v4 (opzionale, free tier: quote live di 15+ bookmaker vs Pinnacle)
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ LIVELLO BRONZE  (data/bronze/*.csv + cache JSON)            │
│ Dati grezzi immutabili scaricati dalle fonti originali      │
└─────────────────────────────────────────────────────────────┘
        │  Entity Resolution (config/team_mapping.yaml)
        │  Es. "Milan", "AC Milan", "A.C. Milan" -> ac_milan
        ▼
┌─────────────────────────────────────────────────────────────┐
│ LIVELLO SILVER  (data/silver/football.duckdb + .parquet)    │
│ Database pulito e normalizzato:                             │
│ • silver_teams (anagrafica squadre)                         │
│ • silver_matches (2.400 partite + xG + quote sharp & max)   │
│ • silver_cup_matches (760 partite UCL/UEL/UECL/Coppa Italia)│
└─────────────────────────────────────────────────────────────┘
        │  Feature Store Point-in-Time (rigorosamente data < t)
        ▼
┌─────────────────────────────────────────────────────────────┐
│ LIVELLO GOLD    (data/gold/features.parquet + vista DuckDB) │
│ 91 feature pre-partita a ZERO data leakage:                 │
│ • Medie esponenziali (EMA 5/10) di gol, xG, xGA, tiri, punti│
│ • Overperformance realizzativa (Gol fatti - xG)             │
│ • Rating Elo pre-partita                                    │
│ • Riposo vero (tutte le coppe), match midweek europei,      │
│   congestione 14 giorni e rischio turnover UCL/UEL ≤ 4g     │
└─────────────────────────────────────────────────────────────┘
        │  Validazione Walk-Forward (expanding window temporale)
        ▼
┌─────────────────────────────────────────────────────────────┐
│ MOTORE DI MODELING, ASSENZE & LINE SHOPPING                 │
│ 1. Dixon-Coles da zero (log-space + time-decay + matrice)   │
│ 2. LightGBM calibrato (calibrazione strettamente temporale) │
│ 3. Ensemble ottimizzato su Log-Loss                         │
│ 4. Correttore Assenze / Infortuni (shift log-space su λ, μ) │
│ 5. Shrinkage Bayesiano vs Mercato Sharp + Line Shopping     │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ INTERFACCE                                                  │
│ • Dashboard Streamlit bilingue (🇮🇹 Italiano / 🇬🇧 English) │
│ • API REST FastAPI (Swagger su /docs)                       │
└─────────────────────────────────────────────────────────────┘
```

### Perché "Zero Data Leakage" è così importante?
Nel machine learning sportivo l'errore più comune è usare per sbaglio informazioni del futuro (per esempio statistiche della partita stessa, o medie calcolate sull'intera stagione). Qui:
- Ogni feature di una partita alla data $t$ viene calcolata **esclusivamente** con partite terminate prima della data $t$ (`match_date < t`).
- Lo verifichiamo automaticamente con test *counterfactual* in `tests/test_anti_leakage.py`: alterando drasticamente il risultato di una partita alla data $t$ (es. da 1-0 a 0-9), **tutte e 91 le feature** di quella partita e di tutte quelle precedenti restano identiche al bit, mentre cambiano solo quelle alla data $t+1$.
- Non viene mai usato `train_test_split` casuale né K-Fold classico: solo **Walk-Forward Validation** (addestri sul passato, predici il mese successivo, avanzi nel tempo e riaddestri).

---

## 2. Glossario Quantitativo (per capire ogni numero in Dashboard)

| Concetto | Cosa significa in parole semplici | Come interpretarlo |
| :--- | :--- | :--- |
| **Dixon-Coles ($\alpha, \beta, \gamma, \rho$)** | Modello statistico sui gol (Poisson bivariata corretta per 0-0, 1-0, 0-1, 1-1) con decadimento temporale (le partite recenti pesano di più). | **$\alpha$ alto** = attacco forte; **$\beta$ basso** = difesa solida; **$\gamma$** = vantaggio casa; **$\rho$** = correlazione bassi punteggi. |
| **xG / xGA (Expected Goals)** | Qualità delle occasioni create (`xG`) e concesse (`xGA`). Molto meno rumoroso dei gol reali. | Se una squadra segna molto più dei propri xG (`GF - xG > 0`), spesso tende a regredire verso la media nelle giornate successive. |
| **Log-Loss** | Misura la qualità delle probabilità previste penalizzando fortemente gli errori "troppo sicuri". | **Più basso è meglio.** Baseline casuale (33/33/33) = `1.0986`; mercato Pinnacle Serie A ≈ `0.954`. |
| **Brier Score** | Errore quadratico medio tra probabilità previste e risultato reale (0 o 1). | **Più basso è meglio.** Baseline uniforme = `0.6667`; Pinnacle ≈ `0.566`. |
| **ECE (Expected Calibration Error)** | Scarto medio tra "probabilità prevista" e "frequenza reale osservata". | Se il modello dice `60%`, dovrebbe verificarsi davvero ~60% delle volte. Sotto `0.02` (2%) la calibrazione è ottima. |
| **Devigging (Power / Multiplicative)** | Rimozione del margine (aggio/vig) del bookmaker dalle quote per ricavare le vere probabilità implicite di mercato. | Il metodo **Power** corregge meglio il *favorite-longshot bias* (i bookmaker caricano proporzionalmente più margine sugli sfavoriti). |
| **Expected Value ($EV$)** | Guadagno medio atteso per ogni euro puntato: $EV = (p \cdot \text{quota}) - 1$. | `EV = +5%` significa che nel lungo periodo quella quota vale +0.05 € per ogni 1 € giocato (se $p$ è ben stimata). |
| **Fractional Kelly ($\alpha = 0.25$)** | Formula matematica che calcola la frazione ottimale del bankroll da puntare in base a vantaggio e quota, ridotta a 1/4 con tetto max **3%** per contenere la varianza. | Protegge il bankroll da drawdown estremi: se $EV \le 0$ la puntata è sempre `0 €`. |
| **Bayesian Market Shrinkage ($\omega$)** | Fonde le probabilità del modello con quelle *devigged* di un bookmaker sharp (es. Pinnacle): $p_{\text{anc}} \propto p_{\text{sharp}}^{1-\omega} \cdot p_{\text{model}}^{\omega}$. | Evita di "sfidare" ciecamente il mercato su notizie che il modello non conosce (es. infortuni last-minute), mantenendo però il segnale statistico del modello. |
| **Line Shopping** | Confrontare le probabilità ancorate contro le quote di **più bookmaker soft** e giocare solo dove un bookmaker è rimasto più alto del valore reale. | È il meccanismo principale con cui i quant sportivi generano valore reale nel lungo periodo. |
| **CLV (Closing Line Value)** | Confronto tra la quota che hai preso e la quota di chiusura di Pinnacle appena prima del fischio d'inizio. | **CLV positivo** = stai battendo regolarmente il mercato più efficiente al mondo (miglior indicatore predittivo di profittabilità futura). |

---

## 3. Risultati Reali del Backtest Walk-Forward (Serie A `24/25`, `25/26`, `26/27` YTD)

Testati **880 match reali out-of-sample** (riaddestramento periodico ogni 28 giorni su finestra espandibile, **zero data leakage**):

| Modello / Strategia | Log-Loss (↓) | Brier (↓) | Bet | ROI % | Yield % | Max Drawdown | CLV Raw / No-Vig | % Beat Close |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Market-Anchored + Best Line (`Max`)** | **0.95447** | **0.56651** | **180** | **+3.95%** | **+4.59%** | **14.73%** | **+7.37% / +3.31%** | **73.33%** |
| Ensemble Puro vs Pinnacle Open (baseline) | 0.97772 | 0.58191 | 739 | -80.41% | -16.92% | 89.06% | -0.44% / -3.72% | 44.93% |
| Pinnacle Closing Line (riferimento) | 0.95393 | 0.56654 | — | — | — | — | — | — |

**Cosa ci insegnano questi numeri:**
1. Scommettere **alla cieca contro Pinnacle** con un modello puramente storico porta a perdite (`-16.9%` yield, CLV no-vig `-3.72%`) perché Pinnacle prezza informazioni in tempo reale (assenze, mercato, formazioni).
2. Integrando **xG + fatica coppe europee + Shrinkage Bayesiano + Line Shopping sulle quote migliori (`Max`)**, il modello seleziona solo i disallineamenti reali (**180 bet invece di 739**), raggiunge **+3.31% di No-Vig CLV**, batte la quota di chiusura nel **73.3% dei casi**, abbatte il Max Drawdown dall'89% al **14.7%** e chiude in positivo (**+4.59% Yield**).

---

## 4. Come Usare il Progetto (Guida Rapida)

### 1. Installazione (su un nuovo PC)
```bash
git clone https://github.com/JerryAnderson996/football-quant-predictor.git
cd football-quant-predictor
uv sync --extra dev
```

### 2. Scaricare/Aggiornare Dati e Addestrare il Modello
Esegui questi comandi ogni settimana dopo la giornata di Serie A:
```bash
# 1. Scarica le 7 stagioni di Serie A (incl. 26/27 + xG) e le coppe europee
uv run python scripts/run_ingestion.py --force

# 2. Rigenera le 91 feature Gold (anti-leakage) e riaddestra l'Ensemble
uv run python scripts/run_training.py --rebuild-features

# 3. (Opzionale) Riesegue il backtest Walk-Forward completo
uv run python scripts/run_backtest.py
```

### 3. Avviare la Dashboard Interattiva (con selettore 🇮🇹 Italiano / 🇬🇧 English)
```bash
uv run streamlit run src/football_predictor/dashboard/app.py
```
Le **4 tab** disponibili:
1. **Partite Live & Line Shopping:** scarica in automatico le prossime partite di **Serie A** e **Champions League**, mostra i giorni di riposo reali, gli alert coppe europee e lo scanner Value Bet.
2. **Predittore & Assenze:** scegli due squadre, inserisci infortuni/squalifiche (per ruolo e peso), confronta quote Sharp vs Soft, calcola EV/Kelly per **1X2, Over/Under 2.5 e Goal/NoGoal** ed esplora la heatmap dei risultati esatti.
3. **Backtest & Calibrazione:** confronta Equity Curve (Line Shopping vs Baseline), curva di calibrazione (Reliability Diagram) e importanza delle feature LightGBM.
4. **Power Ratings Squadre:** grafico a quadranti Attacco ($\alpha$) vs Difesa ($\beta$) e classifica completa Dixon-Coles.

### 4. Avviare le API REST FastAPI
```bash
uv run uvicorn football_predictor.api.main:app --host 127.0.0.1 --port 8000 --reload
```
Documentazione interattiva Swagger su `http://127.0.0.1:8000/docs`.

### 5. Chiavi API Opzionali (`.env`)
Il progetto funziona **subito senza nessuna chiave** (usando ESPN Live Schedule & DraftKings Odds). Se vuoi potenziarlo gratuitamente, copia `.env.example` in `.env` e inserisci:
- `FQP_ODDS_API_KEY` — [The Odds API](https://the-odds-api.com/) (piano gratuito: 500 chiamate/mese → confronta Pinnacle + 15 bookmaker soft).
- `FQP_API_FOOTBALL_KEY` — [API-Football](https://www.api-football.com/) (piano gratuito: 100 chiamate/giorno → infortuni, squalifiche e formazioni ufficiali automatiche).

### 6. Test & Qualità del Codice
```bash
uv run pytest -v
uv run ruff check src scripts tests
```
