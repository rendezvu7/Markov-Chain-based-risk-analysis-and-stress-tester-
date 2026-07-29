# backend/pipeline.py
import time
import json
import os
from src.data_loader import get_prices  

RESULTS_PATH = os.path.join("outputs", "results.json")

def refresh_all_results():
    from main import main
    print("Refreshing all cached results...")
    main()
    print("Refresh complete.")

def scheduler():
    while True:
        refresh_all_results()
        time.sleep(60 * 60 * 24) 

def process_new_ticker(ticker, note=""):
    """Runs the FULL pipeline for one new ticker and merges it into results.json
    without wiping out what's already there."""
    from src.data_loader import get_log_returns
    from src.markov_chain import discertize_states, build_transition_matrix, stationary_distribution
    from src.inequalities import train_test_split_returns, markov_inequality, chebychev_inequality
    from src.regime_model import fit_best_hmm
    from main import convert_json
    import numpy as np

    prices = get_prices(ticker)
    returns = get_log_returns(prices)
    n_states = 3
    states = discertize_states(returns)
    P = build_transition_matrix(states, n_states)
    pi = stationary_distribution(P)

    train_returns, test_returns = train_test_split_returns(returns)
    abs_returns = test_returns.abs()
    a_values = np.linspace(abs_returns.mean(), abs_returns.max() * 0.8, 6)
    mtheoretical_list, mempirical_list = markov_inequality(abs_returns, a_values)
    k_values = [1, 1.5, 2, 2.5, 3]
    ctheoretical_list, cempirical_list = chebychev_inequality(test_returns, k_values)

    X = returns.values.reshape(-1, 1)
    model, best_score = fit_best_hmm(X, 2) 

    new_entry = {
        "P": P, "pi": pi,
        "chebyshev_theoretical": ctheoretical_list, "chebyshev_empirical": cempirical_list,
        "markov_theoretical": mtheoretical_list, "markov_empirical": mempirical_list,
        "hmm_means": model.means_, "hmm_variances": model.covars_,
        "hmm_transition_matrix": model.transmat_,
    }

    try:
        with open(RESULTS_PATH, "r") as f:
            results = json.load(f)
    except FileNotFoundError:
        results = {}

    results[ticker.upper()] = convert_json(new_entry)

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"{ticker.upper()} added to {RESULTS_PATH}")



