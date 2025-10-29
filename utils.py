import numpy as np
from scipy.stats import norm

def simulate_gbm(S0, r, sigma, T, N, num_simulations):
    """
    Simulate stock prices using Geometric Brownian Motion under risk-neutral measure.
    
    Parameters:
    - S0: Initial stock price
    - r: Risk-free rate
    - sigma: Volatility
    - T: Time horizon (years)
    - N: Number of time steps
    - num_simulations: Number of simulation paths
    
    Returns:
    - time_grid: Array of time points
    - stock_paths: Array of simulated stock prices (num_simulations x N+1)
    """
    dt = T / N
    time_grid = np.linspace(0, T, N + 1)
    
    # Initialize stock paths array
    stock_paths = np.zeros((num_simulations, N + 1))
    stock_paths[:, 0] = S0
    
    # Generate random shocks
    Z = np.random.standard_normal((num_simulations, N))
    
    # Simulate GBM under risk-neutral measure: dS = r*S*dt + sigma*S*dW
    for i in range(N):
        stock_paths[:, i + 1] = stock_paths[:, i] * np.exp(
            (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[:, i]
        )
    
    return time_grid, stock_paths

def compute_discounted_prices(stock_paths, r, time_grid):
    """
    Compute discounted stock prices: S_tilde = S_t * exp(-r*t)
    """
    discount_factors = np.exp(-r * time_grid)
    discounted_paths = stock_paths * discount_factors
    return discounted_paths

def black_scholes_call(S0, K, r, sigma, T):
    """
    Calculate European Call option price using Black-Scholes formula.
    """
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    call_price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price

def monte_carlo_option_price(stock_paths, K, r, T):
    """
    Calculate option price using Monte Carlo simulation.
    
    C = exp(-rT) * E[max(S_T - K, 0)]
    """
    terminal_prices = stock_paths[:, -1]
    payoffs = np.maximum(terminal_prices - K, 0)
    option_price = np.exp(-r * T) * np.mean(payoffs)
    
    return option_price, payoffs

def verify_martingale_property(discounted_paths, time_grid):
    """
    Verify martingale property: E[S_tilde_t] should be constant over time.
    """
    mean_discounted = np.mean(discounted_paths, axis=0)
    std_discounted = np.std(discounted_paths, axis=0)
    
    return mean_discounted, std_discounted
