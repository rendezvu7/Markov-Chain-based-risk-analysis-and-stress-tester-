mu = returns.mean()
sigma = np.std(returns)

k_values = [1, 1.5, 2, 2.5, 3]

for k in k_values:
    theoretical = 1 / k ** 2
    empirical = abs(returns - mu >= k * sigma).mean()
    print(f"k={k:.4f}  theoretical={theoretical:.4f}  empirical={empirical:.4f}")