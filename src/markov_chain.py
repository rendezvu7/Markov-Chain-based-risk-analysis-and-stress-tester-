import numpy as np
import pandas as pd

def discertize_states(returns, n_states=3):
    states = pd.qcut(returns, q = n_states, labels = False)
    print(states.head())
    print(states.value_counts())
    return states

def build_transition_matrix(states, n_states=3):
    states_arr = states.values
    counts = np.zeros((n_states, n_states))
    for i in range(0, len(states_arr) - 2):
            counts[states_arr[i], states_arr[i+1]] += 1
    
    row_sums = counts.sum(axis = 1, keepdims = True)
    P = counts / row_sums
    print(P)
    return P


def stationary_distribution(P, tolerance=1e-10, max_iter=10000):
     n_states = P.shape[0]
     pi = np.ones(n_states) / n_states
     tolerance = tolerance
     max_iter = max_iter
     
     for _ in range(max_iter):
         pi_next = pi@P
         diff = np.linalg.norm(pi_next - pi)
         pi = pi_next
         if diff < tolerance:
            break
     
     print(pi)
     print(pi.sum())
     return pi