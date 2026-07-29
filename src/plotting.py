import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors



plt.rcParams.update({
    "figure.facecolor": "#0c1316",
    "axes.facecolor": "#0c1316",
    "axes.edgecolor": "#6fa0c2",
    "axes.labelcolor": "#c7ecd4",
    "text.color": "#c7ecd4",
    "xtick.color": "#8fbfa0",
    "ytick.color": "#8fbfa0",
    "grid.color": "#2e3a42",
    "grid.alpha": 0.5,
    "font.family": "sans-serif",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "figure.dpi": 140,
})

def price_plot(prices, ticker, show=False, save_path=None):
    plt.plot(prices)
    plt.title(f"{ticker} Price")
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()

def hist(returns, ticker, bins=50, show=False, save_path=None):
    plt.plot(returns)
    plt.title(f"{ticker} Returns")
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()

def markov_comparison(a_values, mtheoretical_list, mempirical_list, show=False, save_path=None):
    plt.plot(a_values, mtheoretical_list, marker="o", label="theoretical bound")
    plt.plot(a_values, mempirical_list, marker="s", label="empirical probability")
    plt.xlabel("a")
    plt.ylabel("probability")
    plt.legend()
    plt.title("Markov's inequality")
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()

def chebychev_comparison(k_values, ctheoretical_list, cempirical_list, show=False, save_path=None):
    plt.plot(k_values, ctheoretical_list, marker="o", label="theoretical bound")
    plt.plot(k_values, cempirical_list, marker="s", label="empirical probability")
    plt.xlabel("k")
    plt.ylabel("probability")
    plt.legend()
    plt.title("Chebychev's inequality")
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()

TERMINAL_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "terminal", ["#0c1316", "#2b4854", "#6fa0c2", "#d3ffe0"]
)


def transtition_matrix_heatmap(P, n_states, state_names, show=False, save_path=None):
    fig, ax = plt.subplots()
    im = ax.imshow(P, cmap=TERMINAL_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(n_states)); ax.set_xticklabels(state_names)
    ax.set_yticks(range(n_states)); ax.set_yticklabels(state_names)
    for i in range(n_states):
        for j in range(n_states):
            val = P[i, j]
            text_color = "#0c1316" if val > 0.55 else "#eef3f0"  # dark text on bright cells, light text on dark cells
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax)
    if save_path: plt.savefig(save_path, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)

def hmm_regime_shaded_price_plot(returns, 
                                 prices, 
                                 hidden_states,
                                 ticker, 
                                 show=False, 
                                 save_path=None):
    fig, ax = plt.subplots(figsize=(12,5))
    ax.plot(returns.index, prices.loc[returns.index], color="black", linewidth=1)
    
    in_turbulent = False
    start = None
    
    for date, state in zip(returns.index, hidden_states):
        if state == 1 and not in_turbulent:
            start = date
            in_turbulent = True
    
        elif state == 0 and in_turbulent:
            ax.axvspan(start, date, color="red", alpha=0.2)
            in_turbulent = False
    
    if in_turbulent:
            ax.axvspan(start, returns.index[-1], color="red", alpha=0.2)
    
        
    ax.set_title("Price with HMM Turbulent engine shaded")

    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()

   




