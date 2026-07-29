Markov Chain & Concentration Inequality Risk Analysis and Testing

A Markov chain model of daily returns for six commodities and currency pairs, validated against two distribution-free concentration inequalities (Markov's, Chebyshev's) and cross-checked with an independently-fit Hidden Markov Model of volatility regimes.

What the project does:

1. Pulls 5 years of daily price data (crude oil, natural gas, gold, copper, EUR/USD, CNY/USD) using the `yfinance` library.
2. Converts prices to log returns and discretizes them into Down/Flat/Up states using quantile binning.
3. Builds an empirical Markov transition matrix and solves for its stationary distribution via power iteration (the left eigenvector of the transition matrix for eigenvalue 1).
4. Applies Markov's and Chebyshev's inequalities to bound the probability of large return deviations, and compares those distribution-free theoretical bounds against what actually happened, on a separate test set.
5. Also, Independently fits a Gaussian Hidden Markov Model to detect volatility regimes, without any pre-decided thresholds.
6. Exports all results and plots to an interactive dashboard for cross-asset comparison.

Findings:

1. Daily direction is close to a random walk across every asset tested, commodities and currencies alike. The transition matrix diagonals sit close to 1/3 (uniform)(approximately 33%), showing little short-horizon momentum or mean reversion at a 1-day granularity.
2. Volatility regimes are far more persistent than direction. The HMM found highly sticky calm/turbulent states (self-transition probabilities above 0.95) for crude oil and gold and once volatility changes, it stays that way for many days.
3. CNY/USD shows a different pattern, consistent with its managed exchange-rate policy(PBOC Float Policy)- an unusually dominant, tightly-clustered "flat" state and an HMM structure where shock days snap back to the dominant regime almost immediately, instead of persisting like the freely-floating assets.
4. Both inequality bounds are consistently, looser than reality for e.g. Chebyshev's bound at k=2 standard deviations guarantees "at most 25%," while realized rates were typically under 5%. This gap is itself the useful result: it's a distribution-free worst-case ceiling, useful for conservative stress-testing, not a forecast.

Notes:

1. States are quantile-binned (3 bins) rather than fixed-threshold, to keep sample sizes balanced per state.
2. All Markov chain and other inequality statistics are computed on an 80/20 train/test split respectively, the transition matrix and stationary distribution are fit on train data only, inequality bounds are checked on held-out test data.
3. HMM regime count (2 vs 3) was set for different asset class (2 for commodities, 3 for currencies) based on converging testing on EUR/USD.
4. Results in the hmmlearn's 'monitor_.converged' were validated with a 15-seed random restart search and by inspecting the resulting transition matrices for structural coherence
5. New assets requested will have a default limit of 2 hmm regimes making currency pair results inconsistent.


Project Folder structure:

```
main.py                  #runs the full pipeline
src/
  data_loader.py         # price pull, log returns
  markov_chain.py        # discrete states, transition matrix, stationary distribution
  inequalities.py        # train/test split, Markov's & Chebyshev's inequality comparisons
  regime_model.py         # Gaussian HMM fitting done using various resources and not completely by self
  plotting.py             # graph generation
outputs/
  results.json            # exported numerical result
  graph_results/           # total 36 plots
  dashboard.html           # interactive dashboard
backend/
  app.py
  __init__.py
  pipeline.py

Backend:

The dashboard is served by a FastAPI backend
1.GET /api/results - returns cached results
2.Post /api/results - accepts and queues the pipeline for a given asset/ticker
3.Cached results automatically refresh every 24 hours

How to Run:

pip install yfinance numpy pandas matplotlib hmmlearn
python main.py

To view the dashboard (serve the folder):

cd "disk name\folder name"
uvicorn app:app --reload


Built using:

Python, 'pandas', 'numpy', 'matplotlib', 'hmmlearn', 'yfinance', 'fastapi' No black-box AutoML — every statistic (transition matrix, stationary distribution, inequality bounds) is computed from first principles; the HMM is the one component built on a standard library rather than hand-derived, used deliberately and documented as such above.

