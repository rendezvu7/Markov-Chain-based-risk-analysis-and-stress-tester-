from hmmlearn.hmm import GaussianHMM
import numpy as np

def regime_count(tickers, currency_tickers):
    return 3 if tickers in currency_tickers else 2


def fit_best_hmm(X, n_regimes, n_seeds=15, n_iter=6000):    
        best_model = None
        best_score = -np.inf

        for seed in range(n_seeds):
            candidate = GaussianHMM(n_components=n_regimes, covariance_type="diag", n_iter=n_iter, random_state=seed)
            candidate.fit(X)
            score = candidate.score(X)
            print(f"seed={seed}  score={score:.2f}  converged={candidate.monitor_.converged}")
            if score > best_score:
                best_score = score
                best_model = candidate

        return best_model, best_score     

    

    
