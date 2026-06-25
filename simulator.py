
import numpy as np
from datetime import datetime

class Market:
    """Simulates a prediction market with optional episode-specific price series."""
    def __init__(self, ticker, initial_price, volatility=0.02, price_series=None):
        self.ticker = ticker
        self.current_price = initial_price
        self.volatility = volatility
        self.price_series = price_series or []
        self.series_index = 0
        self.history = [initial_price]
        self.bid = initial_price - 2
        self.ask = initial_price + 2

    def update_price(self, movement):
        if self.series_index < len(self.price_series):
            self.current_price = self.price_series[self.series_index]
            self.series_index += 1
        else:
            noise = np.random.normal(0, self.volatility)
            self.current_price = max(1, min(99, self.current_price + movement + noise))

        self.bid = self.current_price - 2
        self.ask = self.current_price + 2
        self.history.append(self.current_price)
        return self.current_price

    def get_market_data(self):
        return {
            'ticker': self.ticker,
            'mid_price': round(self.current_price, 2),
            'bid': round(self.bid, 2),
            'ask': round(self.ask, 2),
            'spread': round(self.ask - self.bid, 2)
        }

HISTORICAL_PRICE_CONFIG = {
    'BTCD-26JAN2017': {'start': 52, 'trend': 0.02, 'volatility': 0.03, 'seed': 101},
    'HIGHNY-26JAN20': {'start': 65, 'trend': 0.005, 'volatility': 0.01, 'seed': 102},
    'NFLGAME-26JAN11': {'start': 55, 'trend': 0.01, 'volatility': 0.025, 'seed': 103},
    'ELECTION-28NOV': {'start': 55, 'trend': 0.008, 'volatility': 0.02, 'seed': 104}
}


def get_episode_price_series(episode_name, total_steps):
    config = HISTORICAL_PRICE_CONFIG.get(episode_name)
    if not config:
        return []

    rng = np.random.RandomState(config['seed'])
    prices = [config['start']]
    for _ in range(total_steps):
        movement = config['trend'] + rng.normal(0, config['volatility'])
        next_price = max(1, min(99, prices[-1] + movement))
        prices.append(round(next_price, 2))
    return prices[1:]


class Portfolio:
    """Track cash, positions, pending orders, trade history, and equity."""
    def __init__(self, bankroll):
        self.bankroll = bankroll
        self.cash = bankroll
        self.positions = {}
        self.trades = []
        self.equity_history = [bankroll]
        self.pending_orders = []

    def add_position(self, ticker, qty, price, fee):
        if qty > 0:
            cost = qty * price + fee
            if self.cash < cost:
                return False
            self.cash -= cost
        else:
            proceeds = (-qty) * price - fee
            self.cash += proceeds

        self.positions[ticker] = self.positions.get(ticker, 0) + qty
        self.trades.append({
            'ticker': ticker,
            'side': 'BUY' if qty > 0 else 'SELL',
            'qty': abs(qty),
            'price': price,
            'fee': fee,
            'timestamp': datetime.now()
        })
        return True

    def place_limit_order(self, ticker, side, qty, price):
        self.pending_orders.append({
            'ticker': ticker,
            'side': side,
            'qty': qty,
            'price': price,
            'timestamp': datetime.now()
        })

    def process_pending_orders(self, market_data, step=None):
        fills = []
        remaining_orders = []
        bid = market_data.get('bid', 0)
        ask = market_data.get('ask', 0)

        for order in self.pending_orders:
            ticker = order['ticker']
            side = order['side']
            price = order['price']
            qty = order['qty']

            if side == 'BUY' and ask <= price:
                fee = calculate_fee(price, qty, 'limit')
                if self.add_position(ticker, qty, price, fee):
                    self.trades[-1]['step'] = step
                    self.trades[-1]['order_type'] = 'limit'
                    fills.append(order)
                    continue
            elif side == 'SELL' and bid >= price:
                fee = calculate_fee(price, qty, 'limit')
                if self.add_position(ticker, -qty, price, fee):
                    self.trades[-1]['step'] = step
                    self.trades[-1]['order_type'] = 'limit'
                    fills.append(order)
                    continue

            remaining_orders.append(order)

        self.pending_orders = remaining_orders
        return fills

    def calculate_equity(self, current_prices):
        mtm_value = sum(self.positions.get(t, 0) * current_prices.get(t, 0)
                       for t in self.positions)
        total_equity = self.cash + mtm_value
        self.equity_history.append(total_equity)
        return total_equity

    def get_pnl(self, settlement_prices):
        pnl = 0
        for ticker, qty in self.positions.items():
            settlement_price = settlement_prices.get(ticker, 0)
            pnl += qty * settlement_price
        return self.cash + pnl - self.bankroll


class RandomAgent:
    """Baseline agent placing random market trades."""
    def __init__(self, name='RandomAgent', seed=42):
        self.name = name
        self.np_random = np.random.RandomState(seed)
        self.position_cap = 10

    def decide_trade(self, market_data, portfolio):
        action = {'action': 'HOLD', 'qty': 0, 'order_type': 'market'}
        if self.np_random.random() < 0.1:
            current_pos = portfolio.positions.get(market_data['ticker'], 0)
            if current_pos < self.position_cap:
                qty = self.np_random.randint(1, 4)
                action = {'action': 'BUY', 'qty': qty, 'order_type': 'market'}
            elif current_pos > -self.position_cap:
                qty = self.np_random.randint(1, 4)
                action = {'action': 'SELL', 'qty': qty, 'order_type': 'market'}
        return action


class BollingerBandsAgent:
    """Mean-reversion agent using limit orders."""
    def __init__(self, name='BollingerBands', window=20, k=2.0):
        self.name = name
        self.window = window
        self.k = k
        self.price_history = []
        self.position_cap = 50

    def decide_trade(self, market_data, portfolio):
        action = {'action': 'HOLD', 'qty': 0, 'order_type': 'limit'}
        price = market_data['mid_price']
        self.price_history.append(price)

        if len(self.price_history) < self.window:
            return action

        recent_prices = self.price_history[-self.window:]
        sma = np.mean(recent_prices)
        std = np.std(recent_prices)
        upper_band = sma + self.k * std
        lower_band = sma - self.k * std
        current_pos = portfolio.positions.get(market_data['ticker'], 0)

        if price < lower_band and current_pos < self.position_cap:
            action = {'action': 'BUY', 'qty': 5, 'order_type': 'limit', 'limit_price': market_data['ask']}
        elif price > upper_band and current_pos > -self.position_cap:
            action = {'action': 'SELL', 'qty': 5, 'order_type': 'limit', 'limit_price': market_data['bid']}
        return action


class LLMAgent:
    """Momentum-based market-taking agent."""
    def __init__(self, name='LLMAgent', momentum_threshold=0.04):
        self.name = name
        self.position_cap = 50
        self.recent_prices = []
        self.momentum_threshold = momentum_threshold

    def decide_trade(self, market_data, portfolio):
        action = {'action': 'HOLD', 'qty': 0, 'order_type': 'market'}
        price = market_data['mid_price']
        self.recent_prices.append(price)

        if len(self.recent_prices) > 1:
            prev_price = self.recent_prices[-2]
            price_change = price - prev_price
            current_pos = portfolio.positions.get(market_data['ticker'], 0)
            if price_change > self.momentum_threshold and current_pos < self.position_cap:
                action = {'action': 'BUY', 'qty': 8, 'order_type': 'market'}
            elif price_change < -self.momentum_threshold and current_pos > -self.position_cap:
                action = {'action': 'SELL', 'qty': 8, 'order_type': 'market'}
        return action


def calculate_fee(price, qty, order_type):
    if order_type == 'market':
        fee_rate = 0.07
    else:
        fee_rate = 0.0175
    fee = fee_rate * price * (1 - price / 100)
    return fee * qty


def run_simulation(episode_name, agents, bankroll=50000, days=30, steps_per_day=288, initial_price=55, volatility=0.015, drift=0.02, seed=None):
    if seed is not None:
        np.random.seed(seed)

    total_steps = days * steps_per_day
    price_series = get_episode_price_series(episode_name, total_steps)
    market = Market(f'KX{episode_name}', initial_price=initial_price, volatility=volatility, price_series=price_series)
    portfolios = {agent.name: Portfolio(bankroll=bankroll) for agent in agents}

    for step in range(1, total_steps + 1):
        movement = np.random.normal(drift, 0.05)
        if step > int(0.8 * total_steps):
            movement += drift * 1.5
        market.update_price(movement)
        market_data = market.get_market_data()

        for agent in agents:
            action = agent.decide_trade(market_data, portfolios[agent.name])
            if action['action'] == 'HOLD':
                continue

            if action['order_type'] == 'market':
                qty = action['qty'] if action['action'] == 'BUY' else -action['qty']
                price = market_data['ask'] if action['action'] == 'BUY' else market_data['bid']
                fee = calculate_fee(price, action['qty'], 'market')
                if portfolios[agent.name].add_position(market_data['ticker'], qty, price, fee):
                    portfolios[agent.name].trades[-1]['step'] = step
                    portfolios[agent.name].trades[-1]['order_type'] = 'market'
            else:
                limit_price = action.get('limit_price')
                if limit_price is None:
                    limit_price = market_data['bid'] if action['action'] == 'BUY' else market_data['ask']
                portfolios[agent.name].place_limit_order(market_data['ticker'], action['action'], action['qty'], limit_price)

        for portfolio in portfolios.values():
            portfolio.process_pending_orders(market_data, step=step)
            portfolio.calculate_equity({market.ticker: market_data['mid_price']})

    settlement_prices = {market.ticker: market.current_price}
    results = {}

    for agent in agents:
        portfolio = portfolios[agent.name]
        pnl = portfolio.get_pnl(settlement_prices)
        return_pct = (pnl / portfolio.bankroll) * 100
        max_dd = abs(min(portfolio.equity_history) - portfolio.bankroll) / portfolio.bankroll * 100
        results[agent.name] = {
            'P&L (₹)': round(pnl, 2),
            'Return (%)': round(return_pct, 2),
            'Max Drawdown (%)': round(max_dd, 2),
            'Total Trades': len(portfolio.trades),
            'Final Equity (₹)': round(portfolio.bankroll + pnl, 2),
            'equity_history': [round(x, 2) for x in portfolio.equity_history],
            'signals': [
                {
                    'type': trade['side'].lower(),
                    'price': round(trade['price'], 2),
                    'time': f"T{trade.get('step', index + 1)}",
                    'pnl': round(portfolio.equity_history[min(trade.get('step', index + 1), len(portfolio.equity_history) - 1)] - portfolio.bankroll, 2),
                    'qty': int(trade['qty']),
                    'orderType': trade.get('order_type', 'market')
                }
                for index, trade in enumerate(portfolio.trades)
            ]
        }

    return results


if __name__ == '__main__':
    agents = [RandomAgent(seed=42), BollingerBandsAgent(), LLMAgent()]
    run_simulation('BTCD-26JAN2017', agents, bankroll=50000, days=2, steps_per_day=100, initial_price=52, volatility=0.03, drift=0.02, seed=42)
