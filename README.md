# LSTM — predykcja kierunku ceny BTC-USD

Sieć rekurencyjna **LSTM** przewidująca kierunek 5-dniowej średniej kroczącej ceny Bitcoina
na podstawie 10 względnych wskaźników technicznych. Projekt zrealizowany w ramach przedmiotu
*Podstawy Sztucznej Inteligencji* (PSI).

**Autor:** Damian Guz

---

## Cel

Klasyfikacja binarna: czy za 5 sesji `SMA(5)` ceny BTC-USD będzie wyższa niż dziś
(**wzrost = 1**, **spadek = 0**).

Cel oparto o wygładzoną średnią kroczącą, a nie o surowy kierunek z dnia na dzień — ten drugi
jest niemal czystym szumem. Miarą sukcesu jest accuracy wyraźnie powyżej baseline (klasy
większościowej).

## Dane

Dzienne notowania `BTC-USD` z ostatnich 8 lat pobierane z Yahoo Finance (`yfinance`).

## Cechy (10, wszystkie względne / bezskalowe)

| Cecha | Co opisuje |
|---|---|
| `sma_small_delta`, `sma_long_delta` | położenie krótkich vs długich średnich kroczących |
| `ema_delta` | zbieżność/rozbieżność EMA (logika MACD) |
| `rsi_delta` | zmiana RSI (wykupienie/wyprzedanie) |
| `vwma_delta` | średnia ważona wolumenem |
| `atr_norm` | zmienność względem ceny |
| `roc5`, `roc10` | momentum 5- i 10-dniowe |
| `ret1` | dzienny zwrot |
| `vol_delta` | odchylenie wolumenu od średniej |

Wszystkie cechy są różnicami lub ilorazami, więc ten sam wzorzec wygląda tak samo niezależnie
od poziomu ceny — model uczy się **kształtu rynku**, a nie tego, w którym roku się znajduje.

## Architektura i podejście

- **Podział chronologiczny 70/15/15** (train/val/test) — bez tasowania, żeby nie podglądać przyszłości.
- **`StandardScaler` dopasowany wyłącznie na zbiorze treningowym** — brak wycieku danych.
- **Sekwencje o oknie 20 dni** podawane na wejście sieci.
- **Model:** dwie warstwy LSTM (48 → 16) z dropoutem (0.3 / 0.2), wyjście `sigmoid`.
  Celowo mały, by ograniczyć przeuczenie na niewielkim zbiorze.
- **Trening:** `Adam(1e-3)`, `binary_crossentropy`, `batch_size=5`, do 200 epok
  z `EarlyStopping` (patience 5, przywracanie najlepszych wag).
- Backend Keras ustawiony na **PyTorch** (`KERAS_BACKEND=torch`).

## Wyniki

| Metryka | Wartość |
|---|---|
| Accuracy (test) | ~0.64 |
| Baseline (klasa większościowa) | ~0.52 |
| ROC-AUC | ~0.72 |

Dodatkowo wykazano, że **trafność rośnie monotonicznie z pewnością modelu**
(odległością `proba` od 0.5): od ~45% dla sygnałów niepewnych do ~80% dla najpewniejszych.
Filtrowanie sygnałów progiem pewności ≥ 0.15 podnosi accuracy z ~64% do ~71% kosztem mniejszej
liczby decyzji.

> **Uwaga:** dokładne liczby zależą od daty pobrania danych (okno 8 lat liczone od dnia uruchomienia).

## Zawartość repozytorium

| Plik | Opis |
|---|---|
| [`lstm_btc_direction.ipynb`](lstm_btc_direction.ipynb) | **Główny notebook** — pełny pipeline (dane → cechy → model → ewaluacja → case studies) |
| [`lstm_btc_direction.pdf`](lstm_btc_direction.pdf) | Eksport notebooka z wynikami (wersja do podglądu bez uruchamiania) |
| [`lstm_stock_signal_experiment.ipynb`](lstm_stock_signal_experiment.ipynb) | Wcześniejszy eksperyment — sygnał KUPUJ dla akcji tech (AAPL, MSFT, GOOGL, NVDA, META); porzucony, bo brak realnego sygnału w danych |
| [`lstm_stock_signal_experiment.pdf`](lstm_stock_signal_experiment.pdf) | Eksport eksperymentu |
| [`dokumentacja_techniczna_lstm.docx`](dokumentacja_techniczna_lstm.docx) | Dokumentacja techniczna projektu |

## Droga do rozwiązania — eksperyment, który nie wyszedł

Główny model BTC-USD nie powstał od razu. Poprzedziła go inna próba, której porażka
ukształtowała ostateczne podejście — i to ona jest najcenniejsza pod kątem wniosków.

**Pierwsze podejście** ([`lstm_stock_signal_experiment.ipynb`](lstm_stock_signal_experiment.ipynb)):
sygnał **KUPUJ / NIE KUPUJ** dla pięciu spółek technologicznych (AAPL, MSFT, GOOGL, NVDA, META) —
czy w ciągu 5 sesji cena wzrośnie o ≥ 1.5%. Mimo poprawnej metodologii (znormalizowane cechy,
brak wycieku danych, `class_weight='balanced'` dla mniejszościowej klasy KUPUJ) model **utknął
na poziomie losowości**.

Kluczem okazał się **sanity check za pomocą Random Forest** na tych samych cechach: skoro prosty,
„płaski” model również osiągał ROC-AUC ~0.5, problemem nie była architektura LSTM, lecz **brak
sygnału w samych danych**. To rozstrzygnięcie — czy winny jest model, czy dane — jest tu
najważniejszym wnioskiem metodologicznym.

**Czego nauczył ten eksperyment (i jak zmienił model finalny):**

| Problem w eksperymencie | Wniosek | Zmiana w wersji finalnej (BTC) |
|---|---|---|
| Cel „wzrost o ≥ 1.5% w 5 dni” to próg na surowej cenie — głównie szum | Trzeba przewidywać wielkość o większym stosunku sygnału do szumu | Cel oparty o **kierunek wygładzonej SMA(5)**, nie surowy próg |
| LSTM i Random Forest na poziomie AUC ~0.5 | Ograniczeniem są **dane**, nie model — sygnał techniczny jest już zawarty w cenie (hipoteza rynku efektywnego) | Świadomy wybór instrumentu i celu o realnie wykrywalnym wzorcu |
| Brak punktu odniesienia utrudniał diagnozę | Zawsze warto mieć **prosty model kontrolny** | Każdy wynik raportowany względem baseline klasy większościowej |

**Najważniejsza lekcja:** accuracy > 70% w tego typu zadaniu nie byłaby powodem do dumy, lecz
sygnałem ostrzegawczym o data leakage. Realistyczny, uczciwie zwalidowany wynik to 55–62% —
i właśnie taki osiąga model finalny.

## Uruchomienie

```bash
pip install numpy pandas matplotlib yfinance scikit-learn keras torch
```

Otwórz `lstm_btc_direction.ipynb` w Jupyter / Google Colab i uruchom komórki po kolei.
Notebook samodzielnie pobiera dane z Yahoo Finance — nie wymaga lokalnych plików z danymi.

## Wnioski i ograniczenia

- Cechy względne to fundament — bez nich model uczy się głównie tego, „kiedy w czasie jesteśmy”.
- Cel oparty o wygładzoną SMA(5) niesie więcej sygnału niż surowy kierunek dzienny.
- Pewność modelu jest sama w sobie użytecznym sygnałem do filtrowania decyzji.
- Realistyczna accuracy dla tego typu zadania to 55–62%; **model ma charakter edukacyjny i nie
  nadaje się do realnego inwestowania** bez uwzględnienia kosztów transakcji, poślizgu i ryzyka.
