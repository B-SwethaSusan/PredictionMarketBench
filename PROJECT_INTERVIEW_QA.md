# PredictionMarketBench Interview Preparation Q&A

This document summarizes likely project questions with short but detailed answers for preparation.

## Project Overview

**Project name:** PredictionMarketBench / PredictionBench  
**Domain:** Algorithmic trading, prediction markets, financial simulation  
**Main goal:** Compare different trading agents on simulated prediction-market episodes and identify which strategy gives the best risk-adjusted performance after fees, drawdown, and settlement.

## Tech Stack

- **Backend:** Python, Flask
- **Frontend:** HTML, CSS, JavaScript
- **Simulation engine:** Custom Python event-driven simulator
- **Charts/UI libraries:** Chart.js, Lucide icons, Google Fonts
- **Storage:** JSON file storage for local demo users in `data/users.json`
- **Testing:** Python `unittest`
- **External services supported:** SMTP email verification and Twilio SMS verification through environment variables
- **Optimization/benchmark notes:** SVA/Svatah experiment configuration files are present for benchmark optimization tracking

## Packages And Libraries Used

- **Flask:** Creates backend web server and REST APIs such as `/api/simulate`, `/api/benchmark-summary`, `/api/auth/signin`, and `/api/auth/signup`.
- **flask-cors:** Optional CORS support. The code gracefully falls back if the package is not installed.
- **bcrypt:** Hashes user passwords with a salted adaptive password hash.
- **json:** Reads/writes users and formats validation results.
- **os:** Reads environment variables for auth mode, SMTP, and Twilio settings.
- **re:** Validates emails and phone-related input patterns.
- **secrets:** Generates secure session tokens and verification codes.
- **smtplib + EmailMessage:** Sends email verification codes through SMTP.
- **urllib.parse / urllib.request:** Sends Twilio SMS API requests without an extra SDK.
- **csv / pathlib:** Loads optional episode price data from CSV/JSON files.
- **data_loader:** Loads reproducible real market rows from local CSV files; RandomAgent actions are deterministic from replayed rows.
- **datetime:** Timestamps trades and orders.
- **statistics / math:** Calculates averages, standard deviation, Sharpe ratio, and drawdown.
- **argparse:** Provides CLI arguments for validation script.
- **unittest:** Tests fee logic, cash rejection, simulation output, and benchmark summary.
- **Chart.js:** Draws equity curves, P&L comparison charts, and manual stop-loss charts in the browser.
- **Lucide:** Provides UI icons for buttons, tabs, status indicators, and agent cards.

## Agents, LLM, And Technologies Used

- **RandomAgent:** Baseline strategy that trades deterministically from replayed real rows for reproducibility.
- **BollingerBandsAgent:** Statistical mean-reversion strategy using moving average and standard deviation bands.
- **LLMAgent:** `LLMAgent` is executed through the configured backend runner (`LLM_PROVIDER` + `LLM_ENDPOINT`) and uses structured `TradingDecision` outputs.
- **Default LLM configuration:** local Ollama with `qwen2.5:7b-instruct`, temperature `0.0`, bounded context/output, and structured trading decisions. Another Ollama model can be selected through environment variables.
- **Important interview point:** The repository supports configured Ollama
  inference through a structured trading-decision runner. If the backend is
  unavailable, the LLM agent is skipped or records a deterministic HOLD rather
  than making an untracked request.

## Questions And Answers

### 1. What is the main objective of this project?

The objective is to backtest and compare trading agents in prediction markets. The system simulates market prices, executes trades, applies maker/taker fees, tracks portfolios, and ranks agents using P&L, return, Sharpe ratio, drawdown, fees, fill rate, and trade count.

### 2. What problem does the project solve?

It provides a risk-free environment to compare trading strategies before real-world deployment. Instead of guessing which strategy works, users can run simulations and compare agents using consistent metrics.

### 3. What is the tech stack of this project?

The backend is built with Python and Flask. The frontend is a single HTML/CSS/JavaScript file. Chart.js is used for charts, Lucide for icons, JSON for simple user storage, and Python `unittest` for regression tests.

### 4. What are the main files in the project?

`app.py` contains Flask routes, authentication, API formatting, and benchmark endpoints. `agents.py` and `historical_replay.py` contain the agent, market, portfolio, fee, stop-loss, and replay logic. `trading_simulator.html` contains the browser UI. `test_regression.py` and `test_llm_agent.py` contain tests. `validate_against_paper.py` compares local metrics with paper-style metrics.

### 5. How does the backend communicate with the frontend?

The frontend uses JavaScript `fetch()` calls to Flask endpoints. For example, it sends simulation inputs to `/api/simulate`, then renders returned JSON into metric cards, charts, trade history, and best-agent recommendations.

### 6. What does `/api/simulate` do?

It receives selected episode, bankroll, agents, price range, and stop-loss settings. It creates selected agent objects, runs `run_simulation()`, converts internal probability prices into UI asset prices, formats metrics, and returns JSON to the frontend.

### 7. What agents are implemented?

Three agents are implemented: `RandomAgent`, `BollingerBandsAgent`, and `LLMAgent`. RandomAgent is a baseline, BollingerBandsAgent is statistical mean reversion, and LLMAgent is backend-driven structured-decision trading via the configured provider.

### 8. How does RandomAgent work?

RandomAgent decides whether to trade from deterministic conditions on replayed market rows. It acts as a baseline to check whether smarter strategies add value on the same real data.

### 9. How does BollingerBandsAgent work?

BollingerBandsAgent stores recent prices, calculates a simple moving average and standard deviation, and buys when price falls below the lower band. It exits when price returns near the average. It uses limit orders and has a position cap of 50 contracts.

### 10. How does LLMAgent work in the current code?

The current LLMAgent is orchestrated through the backend runner and returns structured TradingDecision outputs from a configured provider; it does not fall back to a local momentum heuristic.

### 11. Which LLM technology is mentioned in the project specification?

The runner asks the configured model to estimate edge and transaction cost
before trading, validates the structured response, and applies the simulator's
risk and fee checks before accepting an action.

### 12. Is a real LLM API integrated in this project?

No. The active code executes `LLMAgent` through the configured runner/backend abstraction in `llm_runner.py`, with live inference executed by the backend configured via environment variables. A good answer is: "The design supports an LLM-agent concept, but the present implementation uses a deterministic proxy for reproducible simulation."

### 13. Why is a RandomAgent needed?

RandomAgent gives a deterministic baseline. If advanced agents cannot beat that baseline after fees and drawdown, then the strategy may not have a real edge.

### 14. What is a prediction market in this project?

A prediction market price represents probability, generally bounded between 1 and 99. A price near 60 means the market roughly implies a 60% probability of the event resolving as YES.

### 15. How is market data simulated?

The simulator loads real prediction-market rows from `data/kaggle/polymarket_markets.csv`. If the CSV is missing or unusable, it raises an error instead of generating prices.

### 16. What is the role of the `Market` class?

`Market` stores ticker, current price, bid, ask, spread, and price history. It updates prices at every step and exposes market data to agents.

### 17. What is the role of the `Portfolio` class?

`Portfolio` tracks bankroll, cash, positions, pending orders, trades, equity history, fees, rejected orders, stop-loss state, and final P&L. It is the accounting layer of the simulator.

### 18. How are fees calculated?

The fee formula is `fee_rate * price * (1 - price / 100) * qty`. Market orders use 7% taker fee and limit orders use 1.75% maker fee, so limit orders are cheaper.

### 19. What is the difference between market and limit orders here?

Market orders execute immediately at ask for buys or bid for sells but pay higher fees. Limit orders are placed at a specified price and only fill when bid/ask conditions match, but they pay lower fees.

### 20. How does stop loss work?

The stop-loss system stores entry price, direction, and stop-loss price for active positions. If market price crosses the stop threshold, the portfolio closes the position and records stop-loss metrics such as triggers, capital protected, average stop-loss loss, and maximum risk saved.

### 21. What metrics are returned by the simulator?

The simulator returns P&L, return percentage, max drawdown, Sharpe ratio, fees paid, fill rate, total trades, contracts traded, orders placed, rejected orders, final equity, stop-loss metrics, equity history, and trade signals.

### 22. How is the best agent selected?

In `/api/simulate`, the best agent is selected by highest P&L among the agents included in that run. The benchmark summary also considers episode wins and total P&L.

### 23. What is Sharpe ratio and why is it used?

Sharpe ratio measures return per unit of volatility. It is useful because an agent with slightly lower profit but much lower volatility may be safer than an agent with unstable returns.

### 24. What is max drawdown?

Max drawdown is the largest percentage decline from a previous equity peak. It shows worst-case loss during the simulation and helps evaluate risk.

### 25. What authentication features are included?

The backend supports signup, verification, signin, guest login, session tokens, and logout. Users are stored in `data/users.json`. Demo mode can auto-create users unless strict auth mode is enabled.

### 26. How are email and mobile verification handled?

Email verification uses SMTP settings from environment variables. SMS verification uses Twilio credentials from environment variables and sends a direct API request through `urllib.request`.

### 27. What frontend features are included?

The UI includes landing/auth screens, simulation setup, agent selection, stop-loss controls, result cards, charts, trade history, buy/sell manual trading panel, guide section, and exportable HTML report.

### 28. Why is Chart.js used?

Chart.js is used to visualize equity history, agent P&L comparison, and manual price/stop-loss movement. This makes performance easier to understand than raw numeric tables.

### 29. What tests are included?

Regression tests verify that limit fees are lower than market fees, invalid buys do not create negative cash, simulation returns LLMAgent as best for the tested setup, and benchmark summary aggregates episodes correctly.

### 30. What are the main limitations of the current project?

The current project supports backend-configured LLMAgent execution through the configured provider transport. User storage is JSON-based rather than a production database, sessions are in memory, and demo authentication is enabled by default for local use. These choices are not production-grade.

### 31. How would you improve this project?

I would add a real database, persistent session management, rate limiting and CSRF protection, stricter liquidity simulation, better error handling, and more tests for stop-loss and order matching.

### 32. How would you explain this project in one minute?

PredictionBench is a Flask and JavaScript-based trading simulator that compares Random, Bollinger Bands, and LLM-inspired agents on prediction-market episodes. It simulates prices, orders, fees, portfolio equity, stop losses, and settlement, then ranks agents using P&L and risk metrics. The frontend provides charts, trade history, and exportable reports so users can understand which strategy performed best and why.

## Quick Revision Points

- Project compares agents, not real-money trading, with LLMAgent using the configured backend provider by default.
- Backend: Flask APIs plus custom simulator.
- Frontend: single HTML file with JavaScript, Chart.js, and Lucide.
- Core agents: Random, Bollinger Bands, LLM-inspired momentum agent.
- Current LLMAgent is configured through the Ollama backend and can run the
  selected model available on that Ollama instance.
- Important metrics: P&L, return, Sharpe, drawdown, fees, fill rate, trades.
- Stop loss is implemented in both backend simulation and manual frontend trading.
- Main limitation: this is a local repository setup; production hardening (storage, auth, and deployment controls) is still required.
