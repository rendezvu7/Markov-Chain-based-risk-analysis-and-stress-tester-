import yfinance as yf
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
import matplotlib.pyplot as plt
import os
from src.data_loader import get_prices, get_log_returns
from src.markov_chain import discertize_states, build_transition_matrix, stationary_distribution
from src.inequalities import train_test_split_returns, markov_inequality, chebychev_inequality
from src.regime_model import fit_best_hmm, regime_count
from src.plotting import (price_plot,
                          hist,
                          markov_comparison,
                          chebychev_comparison,
                          transtition_matrix_heatmap,
                          hmm_regime_shaded_price_plot)
import json
import threading   






output_dir = "outputs" 
graphs_dir = os.path.join(output_dir, "graph_results")
os.makedirs(output_dir, exist_ok = True)

SHOW_PLOTS = False
SAVE_PLOTS = False

def make_path(name, ticker):
    if SAVE_PLOTS:
        return os.path.join(graphs_dir, f"{name}_{ticker}.png")
    return None

import json

def convert_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: convert_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [convert_json(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value






def main():
    tickers = ["CL=F", "GC=F", "EURUSD=X", "CNYUSD=X", "NG=F", "HG=F"]
    currency_tickers = ["EURUSD=X", "CNYUSD=X"]
    regime_counts = {ticker: regime_count(ticker, currency_tickers) for ticker in tickers}

    results = {}
    n_states = 3
    state_names = ["Down", "Flat", "Up"]

    for ticker in tickers:
        prices = get_prices(ticker)
        returns = get_log_returns(prices)

        states = discertize_states(returns)
        P = build_transition_matrix(states, n_states)
        pi = stationary_distribution(P)

        train_returns, test_returns = train_test_split_returns(returns)
        abs_returns = test_returns.abs()
        a_values = np.linspace(abs_returns.mean(), abs_returns.max() * 0.8, 6)
        mtheoretical_list, mempirical_list = markov_inequality(abs_returns, a_values)
        k_values = [1, 1.5, 2, 2.5, 3]
        ctheoretical_list, cempirical_list = chebychev_inequality(test_returns, k_values)

        X = returns.values.reshape(-1,1)
        n_regimes = regime_counts[ticker]
        model, best_score = fit_best_hmm(X, n_regimes)
        hidden_states = model.predict(X)
        
        print("means: ", model.means_)
        print("variances: ", model.covars_)
        print("Best transition matrix: ", model.transmat_)

        
        for period_label, days in [("1y", 252), ("3y", 756), ("5y", None)]:
            sliced_prices = prices if days is None else prices.iloc[-days:]
            price_plot(sliced_prices, ticker, show=SHOW_PLOTS, save_path=make_path(f"price_{period_label}", ticker))
        returns_graph = hist(returns, ticker, show = SHOW_PLOTS, save_path=make_path("returns_hist", ticker))
        markov_inequality_graph = markov_comparison(a_values, 
                                                mtheoretical_list, 
                                                mempirical_list, 
                                                show = SHOW_PLOTS,
                                                save_path=make_path("markov_inequality", ticker))
        chebychev_inequality_graph = chebychev_comparison(k_values, 
                                                      ctheoretical_list,
                                                      cempirical_list, 
                                                      show = SHOW_PLOTS,
                                                      save_path=make_path("chebyshev_inequality", ticker))
        transtition_matrix_heatmap_graph = transtition_matrix_heatmap(P, n_states, 
                                                                  state_names, 
                                                                  show = SHOW_PLOTS,
                                                                  save_path=make_path("transition_matrix", ticker))
        hmm_regime_shaded_price_graph = hmm_regime_shaded_price_plot(returns, 
                                 prices, 
                                 hidden_states, 
                                 ticker,
                                 show = SHOW_PLOTS,
                                 save_path=make_path("hmm_regimes", ticker)
                                 )

        results[ticker] = {
                        "P": P,
                        "pi": pi,
                        "chebyshev_theoretical": ctheoretical_list, 
                        "chebyshev_empirical": cempirical_list,
                        "markov_theoretical": mtheoretical_list,
                        "markov_empirical": mempirical_list,
                        "hmm_means": model.means_ ,
                        "hmm_variances": model.covars_,
                        "hmm_transition_matrix": model.transmat_
        
        
                }

    safe_results = convert_json(results)
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(safe_results, f, indent=2)
        print("Wrote results to:", os.path.abspath(os.path.join(output_dir, "results.json")))


if __name__ == "__main__":
    main()
    

    

    

    

    

    
    


    

    
    

    
    

    

    


