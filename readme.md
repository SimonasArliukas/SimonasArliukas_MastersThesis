# Exploring moving averages for forecasting financial time series

Code for the master's thesis *Exploring moving averages for forecasting financial time series*
(Vilnius University, 2026). The code tests whether a neural network moving average (NN MA) gets a
better smoothness-to-lag ratio than classical moving averages, and whether this helps to predict
the price and the volatility of 5 regional stock portfolios 5 days ahead.

## Setup

The code was run in a pyenv virtual environment called `Master_venv` (Python 3.12.0). The file
`.python-version` in the repository root tells pyenv to switch to this environment automatically
whenever you are inside the repository folder.

1. Install pyenv and the pyenv-virtualenv plugin (macOS, with Homebrew):

   ```
   brew install pyenv pyenv-virtualenv
   echo 'eval "$(pyenv init -)"' >> ~/.zshrc
   echo 'eval "$(pyenv virtualenv-init -)"' >> ~/.zshrc
   exec zsh
   ```

   On Linux use `curl https://pyenv.run | bash` instead of Homebrew and add the same two lines to
   `~/.bashrc`.

2. Create the environment and install the packages, from the repository root:

   ```
   pyenv install 3.12.0
   pyenv virtualenv 3.12.0 Master_venv
   cd Master_Thesis              # pyenv now activates Master_venv
   pip install -r requirements.txt
   ```

3. Check that the environment is active: `python --version` should print `Python 3.12.0` and
   `pyenv version` should print `Master_venv`.

`requirements.txt` pins the exact versions of the packages used for the thesis. To run the
notebook in VS Code or Jupyter, select the `Master_venv` kernel
(`~/.pyenv/versions/Master_venv/bin/python`).

Without pyenv, any Python 3.12 virtual environment works:

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. What the code does

The folders follow the order of the thesis: the data (Section 3), the comparison of moving
averages (Sections 4.4–4.5), the forecasting experiments (Sections 4.6–4.8 and 5) and the
robustness checks (Section 4.9).

```
Prices/                 daily closing prices of the 47 stocks (input data)
Data/                   the equal-weighted portfolio returns with the data split (input data)
Preprocessing/          downloading the prices and building the portfolios
Notebooks/              exploratory data analysis (Figure 1, Tables 1–3)
Price/Src/              moving average comparison, price forecasting, robustness checks
Volatility/Src/         volatility forecasting
Price|Volatility/Results/   saved fits, forecasts and result tables
Price|Volatility/Plots/     Figure 4
```

### Data

| File | Contents |
|---|---|
| `Prices/portfolios_stocks_since_2005.csv` | Daily closing prices of the 47 stocks (Table 8), January 2005 to September 2026. |
| `Data/three_portfolios_returns_2005.pkl` | Daily returns of the 5 equal-weighted portfolios (US, UK, Germany, France, Lithuania), split into the training (2005–2020), validation (2020–2023) and holdout (2023–2026) sets. |

### Preprocessing

| Script | What it does |
|---|---|
| `Preprocessing/download_prices.py` | Lists the stocks of every portfolio and downloads their daily closing prices from Yahoo Finance. It converts Lithuanian prices quoted in litas before 2015 to euros, removes price glitches that revert within a few days, and drops stocks without data from 2005. Writes `Prices/portfolios_stocks_since_2005.csv`. |
| `Preprocessing/build_portfolios.py` | Builds the equal-weighted (1/N) portfolio of every region on the common trading days and splits the data chronologically into 70% training, 15% validation and 15% holdout. Writes `Data/three_portfolios_returns_2005.pkl`. |

### Exploratory data analysis

| Notebook | What it does |
|---|---|
| `Notebooks/exploratory_data_analysis.ipynb` | Builds the portfolio prices, the mean-reverting price `P_t / SMA50_t − 1` and the 20-day realized volatility. It draws Figure 1, runs the augmented Dickey–Fuller test (Table 1), the descriptive statistics (Table 2) and the multivariate ARCH-LM test (Table 3). Exports them to `Notebooks/Plots/` as PNG, CSV and LaTeX. |

### Comparison of moving averages (Figure 4)

| Script | What it does |
|---|---|
| `Price/Src/moving_average_comparison.py` | Replicates the smoothness–accuracy comparison of Raudys and Pabarškaitė (2018) and adds the NN MA. The custom moving average (CMA) is fitted as a linear program, and the NN MA starts from the CMA and learns a non-linear correction to it. Both are fitted on synthetic data only: random walks for the price, GARCH-t processes for the volatility. SMA, EMA, WMA, TSEMA, CMA and the NN MA are then compared at equal levels of smoothness on 1000 new synthetic series and on the 47 stocks. Prints the comparison tables and draws Figure 4. |
| `Price/Src/neural_networks.py` | The networks of the price pipeline: the causal convolutional network used as the NN MA, and the GRU, LSTM and Transformer forecasters with the price loss (equation 19). |
| `Price/Src/price_data.py` | Loads the stock prices and the portfolio prices, and defines the walk-forward folds of the price experiment. |

### Price forecasting (Tables 4 and 6)

| Script | What it does |
|---|---|
| `Price/Src/price_forecasting.py` | Predicts the 5-day price change scaled by the 50-day moving average with GRU, LSTM and Transformer models pooled over the regions. Three inputs are compared: the raw price path, and the raw path plus the path smoothed by the NN MA or by the EMA (matched to the NN MA's smoothness). The NN MA period and the hyperparameters are chosen on the first 3 folds of an expanding walk-forward, and the results are reported on the last 2 folds. Every prediction is converted back to the price and compared with the random walk on IC and RMSE, using block bootstrap tests. Writes `Price/Results/price_forecasting/results.csv`. |

### Volatility forecasting (Tables 5 and 7)

| Script | What it does |
|---|---|
| `Volatility/Src/volatility_forecasting.py` | Predicts the 20-day realized volatility 5 days ahead with GRU, LSTM and Transformer models pooled over the regions (one-hot region input). The models predict the difference between the future log volatility and the EWMA anchor and are trained with QLIKE (equation 20). Three inputs are compared: the inputs of Table 9 (raw), the same plus the volatility smoothed by the NN MA, and the same plus the volatility smoothed by an EMA of equal smoothness. The NN MA period is chosen on the validation set. On the holdout set, every forecast is converted back to the actual volatility and compared with GARCH(1,1) on IC, RMSE and QLIKE, using block bootstrap tests. Writes `Volatility/Results/volatility_forecasting/results.csv`. |
| `Volatility/Src/volatility_data.py` | The inputs of Table 9 (log volatility at 5, 20, 60 and 120 days, log absolute return, sign channels), the EWMA anchor, the target and the pooled datasets with the training, validation and holdout split. |
| `Volatility/Src/volatility_networks.py` | The GRU, LSTM and Transformer forecasters, the QLIKE loss, training with the best validation checkpoint, and the forecast (anchor plus predicted difference). |
| `Volatility/Src/garch_benchmark.py` | The GARCH(1,1) benchmark (equation 15), refitted every 21 trading days on all earlier returns. |
| `Volatility/Src/bootstrap_tests.py` | Statistics used by both forecasting experiments: correlation, moving block bootstrap, QLIKE and the Holm correction. |

### Robustness checks (Section 4.9)

| Script | What it does |
|---|---|
| `Price/Src/robustness_checks.py` | Two checks of the NN MA on price. Firstly, the network is evolved with a genetic algorithm that minimizes the lag and the smoothness at the same time (multi-criterion optimization). Secondly, the network is trained to predict the moving average a few days ahead, to remove its lag. Both are compared with the CMA at equal smoothness. |

### Results

| Folder | Contents |
|---|---|
| `Price/Results/moving_average_comparison/` | Fitted CMAs and NN MAs (`fits.pt`) and their evaluation, price. |
| `Price/Results/moving_average_comparison_garch_t/` | The same, fitted on GARCH-t increments (robustness check). |
| `Volatility/Results/moving_average_comparison/` | The same for the 20-day volatility. |
| `Price/Results/price_forecasting/` | Smoothed paths, tuned hyperparameters, forecasts of every model and `results.csv` (Tables 4 and 6). |
| `Volatility/Results/volatility_forecasting/` | Tuned hyperparameters, forecasts of every model and `results.csv` (Tables 5 and 7). |
| `Price/Results/robustness_checks/` | Genetic algorithm and predict-ahead fits and evaluations. |
| `Price/Plots/`, `Volatility/Plots/` | Figure 4 (price and volatility panels). |

## 2. How to run it

### Environment

Set up the environment as described in [Setup](#setup) at the top.

All commands are run from the folder of the script. Every script saves what it computes to its
`Results` folder and skips that step when the file already exists, so a finished run only prints
the tables again. Delete a results folder to recompute it from scratch.

### Reproducing the thesis

Run the steps in this order. Every command is run from the folder given in its step. Each step
prints its table in the terminal and saves it to the file in the last column.

| Step | Thesis output | Folder | Command | Output |
|---|---|---|---|---|
| 1 | Data (optional, already included) | `Preprocessing` | `python download_prices.py` then `python build_portfolios.py` | `Prices/`, `Data/` |
| 2 | Figure 1, Tables 1–3 | `Notebooks` | open `exploratory_data_analysis.ipynb`, run all cells | `Notebooks/Plots/` |
| 3 | Figure 4 (a), price | `Price/Src` | `python moving_average_comparison.py` | `Price/Plots/figure4_moving_average_comparison.png` |
| 4 | Figure 4 (b), volatility | `Price/Src` | `RAUDYS_PROCESS=garchvol python moving_average_comparison.py` | `Volatility/Plots/figure4_moving_average_comparison.png` |
| 5 | Section 4.4, GARCH-t check | `Price/Src` | `RAUDYS_PROCESS=garch python moving_average_comparison.py` | `Price/Plots/figure4_moving_average_comparison_garch_t.png` |
| 6 | Tables 4 and 6 | `Price/Src` | `python price_forecasting.py` | `Price/Results/price_forecasting/results.csv` |
| 7 | Tables 5 and 7 | `Volatility/Src` | `python volatility_forecasting.py` | `Volatility/Results/volatility_forecasting/results.csv` |
| 8 | Section 4.9 | `Price/Src` | `python robustness_checks.py ga`, then `ahead`, then `report` | printed tables, `Price/Results/robustness_checks/` |

Steps 3 and 4 must come before steps 6 and 7, because the forecasting scripts load the NN MA
fitted in `fits.pt`.

The fitted models and forecasts are already in the `Results` folders, so every command above only
prints the tables again, in seconds. The one exception is the `evaluation.npz` files of steps 3–5
(61 MB each), which are not in the repository: the first run of steps 3–5 recomputes them from the
saved `fits.pt` without refitting, and the `--report` commands below need them. To recompute a step, delete its `Results` folder first. To only
print the tables from the saved results:

```
cd Price/Src
python moving_average_comparison.py --report                         # Figure 4 (a)
RAUDYS_PROCESS=garchvol python moving_average_comparison.py --report # Figure 4 (b)
RAUDYS_PROCESS=garch python moving_average_comparison.py --report    # GARCH-t check
python price_forecasting.py eval                                     # Tables 4 and 6
python robustness_checks.py report                                   # Section 4.9
cd ../../Volatility/Src
python volatility_forecasting.py                                     # Tables 5 and 7
```

`volatility_forecasting.py` does not tune the forecasters. It reads the tuned hyperparameters from
`Volatility/Results/volatility_forecasting/hyperparameters_*.json`, so keep these files when you
delete the folder.

Approximate run times from scratch: step 3 about 6 hours, step 6 several hours, step 7 about
1 hour, step 8 about 1.5 hours, the rest a few minutes. They are for a laptop with 8 CPU cores. The forecasting scripts use all cores but one or
two; `moving_average_comparison.py` uses 3 worker processes (set `RAUDYS_WORKERS` to change it)
and `robustness_checks.py` 4 threads (`NMA_THREADS`).
