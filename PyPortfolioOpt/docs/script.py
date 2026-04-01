import os
import pandas as pd
from pypfopt import EfficientFrontier
from pypfopt import risk_models
from pypfopt import expected_returns

# Read in price data
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
csv_path = os.path.join(base_dir, 'tests', 'resources', 'stock_prices.csv')
df = pd.read_csv(csv_path, parse_dates=True, index_col='date')

# Calculate expected returns and sample covariance
mu = expected_returns.mean_historical_return(df)
S = risk_models.sample_cov(df)

# Optimize for maximal Sharpe ratio
ef = EfficientFrontier(mu, S)
raw_weights = ef.max_sharpe()
cleaned_weights = ef.clean_weights()

for name, value in cleaned_weights.items():
    print(f"{name}: {value:.4f}")

exp_return, volatility, sharpe = ef.portfolio_performance(verbose=True)