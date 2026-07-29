import numpy as np
import pandas as pd


def train_test_split_returns(returns, train_frac=0.8):
    split_point = int(len(returns) * train_frac)
    train_returns = returns.iloc[:split_point]
    test_returns = returns.iloc[split_point:]
    return train_returns, test_returns

def markov_inequality(abs_returns, 
                      a_values, 
                      ):
    
    
    mtheoretical_list = []
    mempirical_list = []
    
    for a in a_values:
        theoretical = abs_returns.mean() / a #markov's inequality formula
        empirical = (abs_returns >= a).mean()
        mtheoretical_list.append(theoretical)
        mempirical_list.append(empirical)
        print(f"a={a:.4f}  theoretical={theoretical:.4f}  empirical={empirical:.4f}")

    return mtheoretical_list, mempirical_list

def chebychev_inequality(returns, 
                         k_values, 
                         ):
    mu = returns.mean()
    sigma = np.std(returns)
    ctheoretical_list = []
    cempirical_list = []
    
    
    
    for k in k_values:
        theoretical = 1 / k ** 2
        empirical = (abs(returns - mu) >= k * sigma).mean()
        ctheoretical_list.append(theoretical)
        cempirical_list.append(empirical)
        print(f"k={k:.4f}  theoretical={theoretical:.4f}  empirical={empirical:.4f}")

    return ctheoretical_list, cempirical_list