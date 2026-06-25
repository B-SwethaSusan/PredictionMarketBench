from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from simulator import run_simulation, RandomAgent, BollingerBandsAgent, LLMAgent

app = Flask(__name__)
CORS(app)

EPISODES = {
    'bitcoin': {'name': 'Bitcoin', 'ticker': 'BTCD-26JAN2017', 'days': 2},
    'weather': {'name': 'Weather NY', 'ticker': 'HIGHNY-26JAN20', 'days': 2},
    'nfl': {'name': 'NFL Game', 'ticker': 'NFLGAME-26JAN11', 'days': 2},
    'election': {'name': 'Election', 'ticker': 'ELECTION-28NOV', 'days': 30},
    'gold': {'name': 'Gold', 'ticker': 'GOLD-26JAN2017', 'days': 3},
    'silver': {'name': 'Silver', 'ticker': 'SILVER-26JAN2017', 'days': 3},
    'stocks': {'name': 'Stocks', 'ticker': 'NIFTY-26JAN2017', 'days': 5},
    'crude': {'name': 'Crude Oil', 'ticker': 'CRUDE-26JAN2017', 'days': 3},
    'crypto': {'name': 'Ethereum', 'ticker': 'ETH-26JAN2017', 'days': 2},
    'forex': {'name': 'USD/INR', 'ticker': 'FOREX-26JAN2017', 'days': 5},
}

@app.route('/')
def home():
    return send_file('trading_simulator.html')

def _number(value, default, min_value=None, max_value=None):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    if min_value is not None:
        parsed = max(min_value, parsed)
    if max_value is not None:
        parsed = min(max_value, parsed)
    return parsed


def _signal_price(signal_price, price_min, price_max):
    # Simulator prices are prediction-market probabilities (1-99). Map them to the UI's asset range.
    span = max(price_max - price_min, 1)
    probability = max(1, min(99, float(signal_price)))
    return round(price_min + (probability / 100) * span, 2)


@app.route('/api/simulate', methods=['POST'])
def simulate():
    try:
        data = request.json or {}
        episode_id = data.get('episode', 'bitcoin')
        agents_dict = data.get('agents', {'bb': True, 'llm': True, 'rnd': True})

        if episode_id not in EPISODES:
            episode_id = 'bitcoin'

        episode = EPISODES[episode_id]
        bankroll = _number(data.get('bankroll'), 50000, min_value=1000)
        price_min = _number(data.get('priceMin'), 40000)
        price_max = _number(data.get('priceMax'), 100000)
        if price_max <= price_min:
            price_min, price_max = 40000, 100000

        agents = []
        if agents_dict.get('bb'):
            agents.append(BollingerBandsAgent())
        if agents_dict.get('llm'):
            agents.append(LLMAgent())
        if agents_dict.get('rnd'):
            agents.append(RandomAgent(seed=42))

        if not agents:
            agents = [BollingerBandsAgent(), LLMAgent(), RandomAgent(seed=42)]

        results = run_simulation(
            episode_name=episode['ticker'],
            agents=agents,
            bankroll=bankroll,
            days=episode['days'],
            steps_per_day=100,
            seed=42
        )

        formatted_results = {'episode': episode_id, 'agents': {}}

        for agent_name, agent_data in results.items():
            formatted_results['agents'][agent_name] = {
                'pnl': float(agent_data['P&L (₹)']),
                'return': float(agent_data['Return (%)']),
                'maxDrawdown': float(agent_data['Max Drawdown (%)']),
                'trades': int(agent_data['Total Trades']),
                'finalEquity': float(agent_data['Final Equity (₹)']),
                'equityHistory': [float(value) for value in agent_data.get('equity_history', [])],
                'signals': [
                    {
                        'type': signal['type'],
                        'price': _signal_price(signal['price'], price_min, price_max),
                        'time': signal['time'],
                        'pnl': float(signal['pnl']),
                        'qty': int(signal.get('qty', 0)),
                        'orderType': signal.get('orderType', 'market')
                    }
                    for signal in agent_data.get('signals', [])
                ]
            }

        return jsonify(formatted_results)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/episodes', methods=['GET'])
def get_episodes():
    return jsonify({
        'episodes': [
            {
                'id': k,
                'name': v['name'],
                'duration_days': v['days'],
                'volatility': 'High' if k in ['bitcoin', 'crypto'] else 'Low' if k in ['gold', 'forex'] else 'Medium',
                'description': f"{v['name']} prediction market"
            }
            for k, v in EPISODES.items()
        ]
    })

@app.route('/api/agents', methods=['GET'])
def get_agents():
    return jsonify({
        'agents': [
            {'id': 'bb', 'name': 'Bollinger Bands', 'description': 'Mean-reversion strategy using statistical bands', 'default': True},
            {'id': 'llm', 'name': 'LLM Agent', 'description': 'AI-driven strategy using Claude language model', 'default': True},
            {'id': 'rnd', 'name': 'Random Agent', 'description': 'Baseline random agent for comparison', 'default': True},
        ]
    })

if __name__ == '__main__':
    print("🚀 Starting Trading Simulator Backend...")
    print("📊 Website: http://localhost:5000")
    print("⚠️  Press Ctrl+C to stop")
    app.run(debug=True, port=5000)