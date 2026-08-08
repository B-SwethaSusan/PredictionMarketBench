from flask import Flask, jsonify, request, send_file
import json
import os
import random
import re
import secrets
import smtplib
import time
import traceback
from pathlib import Path
from email.message import EmailMessage
from urllib import parse, request as urlrequest
from werkzeug.exceptions import HTTPException
from typing import Any
try:
    import bcrypt
except ImportError:  # pragma: no cover - defensive for environments without bcrypt
    bcrypt = None
from llm_provider_manager import get_provider_manager, initialize_provider_manager
from historical_replay import (
    HistoricalReplayError,
    PAPER_EPISODE_FILES,
    load_metadata,
    load_settlement,
    run_episode_agent_synthetic,
    require_paper_files,
    resolve_paper_episode_id,
    run_historical_agents_isolated,
)
try:
    from flask_cors import CORS
except ModuleNotFoundError:
    def CORS(app):
        return app
try:
    from simulator import run_simulation, RandomAgent, BollingerBandsAgent, LLMAgent
    SIMULATOR_IMPORT_ERROR = None
except ModuleNotFoundError as exc:
    run_simulation = RandomAgent = BollingerBandsAgent = LLMAgent = None
    SIMULATOR_IMPORT_ERROR = exc

app = Flask(__name__)
CORS(app)

@app.after_request
def add_no_cache_headers(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response


@app.errorhandler(Exception)
def handle_unexpected_error(exc):
    if isinstance(exc, HTTPException):
        return jsonify({'error': exc.description, 'type': exc.__class__.__name__}), exc.code
    app.logger.error('Unhandled backend exception: %s\n%s', exc, traceback.format_exc())
    return jsonify({'error': str(exc), 'type': exc.__class__.__name__}), 500

APP_DIR = Path(__file__).resolve().parent
USER_STORE_PATH = APP_DIR / 'data' / 'users.json'
SYNTHETIC_REPLAY_STEPS = int(os.environ.get("SYNTHETIC_REPLAY_STEPS", "240"))
SYNTHETIC_REPLAY_INTERVAL_SECONDS = int(os.environ.get("SYNTHETIC_REPLAY_INTERVAL_SECONDS", "60"))
LLM_PROVIDER_MANAGER = get_provider_manager()
refresh_interval = int(os.environ.get("LLM_DISCOVERY_REFRESH_SECONDS", "30"))
startup_probe_timeout = float(os.environ.get("LLM_STARTUP_PROBE_TIMEOUT_SECONDS", "2.0"))

try:
    initialize_provider_manager(refresh_interval_seconds=refresh_interval, startup_probe_timeout=startup_probe_timeout)
except Exception:
    # keep service startable even when no provider is reachable yet; UI will show not ready.
    pass
PAPER_EPISODES_DIR = Path(os.environ.get('PREDICTIONMARKET_EPISODES_DIR', 'episodes'))
EPISODES = {
    'bitcoin': {'name': 'Bitcoin', 'ticker': 'KXBTCD-26JAN2017', 'days': 2},
    'weather': {'name': 'Weather NY', 'ticker': 'KXHIGHNY-26JAN20', 'days': 2},
    'ncaaf': {'name': 'College Football', 'ticker': 'KXNCAAF-26', 'days': 2},
    'nfl': {'name': 'NFL Game', 'ticker': 'KXNFLGAME-26JAN11BUFJAC', 'days': 3},
}
PAPER_METRICS = {
    'RandomAgent': {'pnl': -5.13, 'return': -0.13, 'maxDrawdown': 0.83, 'trades': 83, 'fillRate': 100.0},
    'LLMAgent': {'pnl': -110.62, 'return': -2.77, 'maxDrawdown': 36.0, 'trades': 2077, 'fillRate': 84.4},
    'BollingerBands': {'pnl': 66.68, 'return': 1.67, 'maxDrawdown': 3.18, 'trades': 714, 'fillRate': 98.6},
}


def _money_value(record: dict[str, Any], key_base: str, default: float = 0.0) -> float:
    for key in (f"{key_base} (USD)", f"{key_base} (₹)", key_base):
        if key in record:
            return float(record[key])
    return float(default)


def _record_number(record: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in record:
            try:
                return float(record[key])
            except (TypeError, ValueError):
                continue
    return float(default)


def _load_users():
    if not USER_STORE_PATH.exists():
        return {}
    try:
        payload = json.loads(USER_STORE_PATH.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}
    if isinstance(payload, dict):
        if isinstance(payload.get('users'), list):
            return {str(user.get('email', '')).lower(): user for user in payload['users'] if isinstance(user, dict) and user.get('email')}
        return {str(email).lower(): user for email, user in payload.items() if isinstance(user, dict)}
    if isinstance(payload, list):
        return {str(user.get('email', '')).lower(): user for user in payload if isinstance(user, dict) and user.get('email')}
    return {}


def _save_users():
    USER_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    USER_STORE_PATH.write_text(json.dumps(USERS_BY_EMAIL, indent=2), encoding='utf-8')


USERS_BY_EMAIL = _load_users()
SESSIONS = {}
VERIFICATIONS = {}
EMAIL_RE = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')
DEMO_AUTH = os.environ.get('PREDICTIONBENCH_DEMO_AUTH', '1').lower() not in {'0', 'false', 'no'}
@app.route('/')
def home():
    ui_path = APP_DIR / 'trading_simulator.html'
    if not ui_path.exists():
        return jsonify({'error': 'Frontend file not found on server.'}), 500
    return send_file(str(ui_path))



def _llm_status(force_refresh=False):
    try:
        status = LLM_PROVIDER_MANAGER.get_status(force_refresh=bool(force_refresh))
    except Exception as exc:
        status = {
            "provider": "Unknown",
            "backend": "Unknown",
            "model": "",
            "endpoint": "",
            "connected": False,
            "modelInstalled": False,
            "ready": False,
            "message": str(exc),
            "candidateStatuses": [],
            "discovery": [],
        }
    if not isinstance(status, dict):
        status = {}
    return status

def _llm_ready():
    status = _llm_status(force_refresh=True)
    return bool(status.get('ready'))

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'ok': True, 'service': 'predictionmarketbench-backend'})


@app.route('/api/config', methods=['GET'])
def app_config():
    status = _llm_status(force_refresh=True)
    return jsonify({
        'ok': True,
        'llmProvider': status.get('provider', 'Unknown'),
        'llmBackend': status.get('backend', 'Unknown'),
        'llmModel': status.get('model', ''),
        'llmEndpoint': status.get('endpoint', ''),
        'llmConnected': bool(status.get('connected')),
        'llmModelInstalled': bool(status.get('modelInstalled')),
        'llmReady': bool(status.get('ready')),
        'llmLatency': status.get('latencyMs'),
        'llmModelList': status.get('modelList', []),
        'llmMessage': status.get('message', ''),
        'paperReplayRequiredFiles': list(PAPER_EPISODE_FILES),
    })


@app.route('/api/llm/health', methods=['GET'])
def llm_health():
    status = _llm_status(force_refresh=True)
    code = 200 if status.get('ready') else 503
    return jsonify(status), code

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


def _ui_price_to_signal(ui_price, price_min, price_max):
    span = max(price_max - price_min, 1)
    probability = ((float(ui_price) - price_min) / span) * 100
    return max(1, min(99, probability))


def _agent_selection_enabled(agents_payload, key, agent_name):
    if isinstance(agents_payload, dict):
        return bool(agents_payload.get(key))
    if isinstance(agents_payload, (list, tuple, set)):
        normalized = {str(value).lower() for value in agents_payload}
        return key in normalized or agent_name.lower() in normalized
    return False



def _paper_episode_id(episode_id):
    return resolve_paper_episode_id(str(episode_id))


def _agent_by_name(name):
    if name == 'RandomAgent':
        return RandomAgent(seed=42)
    if name == 'BollingerBands':
        return BollingerBandsAgent()
    if name == 'LLMAgent':
        return LLMAgent(runner=LLM_PROVIDER_MANAGER.get_runner())
    raise ValueError(f'Unknown agent: {name}')


def _requested_agent_names(payload):
    payload = payload or {}
    requested = []
    if _agent_selection_enabled(payload, 'bb', 'BollingerBands'):
        requested.append('BollingerBands')
    if _agent_selection_enabled(payload, 'llm', 'LLMAgent'):
        requested.append('LLMAgent')
    if _agent_selection_enabled(payload, 'rnd', 'RandomAgent'):
        requested.append('RandomAgent')
    return requested


def _parse_episode_config(episode_id):
    episode = EPISODES.get(episode_id)
    if episode is None:
        raise HistoricalReplayError(f'Unknown episode: {episode_id}')
    return episode


def _benchmark_dataset_meta(episode_key):
    episode = _parse_episode_config(episode_key)
    paper_episode_id = _paper_episode_id(episode_key)
    episode_dir = PAPER_EPISODES_DIR / paper_episode_id

    missing = [name for name in PAPER_EPISODE_FILES if not (episode_dir / name).exists()]
    source = {
        'kind': 'paper_historical_replay',
        'benchmarkType': 'historical',
        'label': 'PredictionMarketBench paper historical replay',
        'filesAvailable': not bool(missing),
        'episodeId': paper_episode_id,
        'episodeKey': episode_key,
        'episodeName': episode['name'],
        'ticker': episode['ticker'],
        'days': episode['days'],
        'requiredFiles': list(PAPER_EPISODE_FILES),
        'missingFiles': missing,
        'sourcePath': str(episode_dir),
    }

    if missing:
        source['kind'] = 'synthetic_replay'
        source['benchmarkType'] = 'synthetic'
        source['label'] = 'Synthetic replay generated by benchmark fallback'
        source['validation'] = {
            'episodesExists': episode_dir.exists(),
            'filesAvailable': False,
            'settlementExists': False,
            'metadataExists': False,
            'feeConfigOk': False,
            'status': 'fallback:sparse_files',
        }
        return source

    try:
        metadata = load_metadata(episode_dir / 'metadata.json')
        settlement = load_settlement(episode_dir / 'settlement.json')
    except Exception as exc:
        source['kind'] = 'synthetic_replay'
        source['benchmarkType'] = 'synthetic'
        source['label'] = 'Synthetic replay generated by benchmark fallback'
        source['validation'] = {
            'episodesExists': True,
            'filesAvailable': False,
            'settlementExists': False,
            'metadataExists': False,
            'feeConfigOk': False,
            'status': str(exc),
        }
        return source

    source['validation'] = {
        'episodesExists': episode_dir.exists(),
        'filesAvailable': True,
        'settlementExists': bool(settlement is not None),
        'metadataExists': bool(metadata),
        'feeConfigOk': bool(isinstance(metadata, dict)),
        'status': 'historical',
    }
    source['metadata'] = metadata
    source['settlement'] = settlement
    source['executionMode'] = metadata.get('execution_mode', 'maker_taker') if isinstance(metadata, dict) else 'maker_taker'
    source['feeModel'] = metadata.get('fee_model_version', 'default') if isinstance(metadata, dict) else 'default'
    source['stopLossDefaults'] = {'type': 'percentage', 'value': 0}
    return source


def _build_agents(agent_names):
    agents = []
    skipped_agents = []
    for name in agent_names:
        if name == 'LLMAgent':
            status = _llm_status(force_refresh=True)
            if not status.get('ready'):
                skipped_agents.append({
                    'agent': name,
                    'reason': status.get('message', 'LLM backend is not ready'),
                    'llmStatus': status,
                })
                continue
            try:
                agents.append((name, LLMAgent(runner=LLM_PROVIDER_MANAGER.get_runner()), status))
            except HistoricalReplayError as exc:
                skipped_agents.append({'agent': name, 'reason': str(exc)})
            continue
        if name == 'BollingerBands':
            agents.append((name, BollingerBandsAgent(), None))
            continue
        if name == 'RandomAgent':
            agents.append((name, RandomAgent(seed=42), None))
            continue
        skipped_agents.append({'agent': name, 'reason': f'Unknown agent: {name}'})

    if not agents:
        skipped_agents.append(
            {
                "agent": "LLMAgent",
                "reason": "No runnable agents were selected by request or backend check",
            }
        )
    return agents, skipped_agents


def _run_paper_replay(episode_id, agent_names, bankroll, stop_loss_config=None):
    episode = _parse_episode_config(episode_id)
    paper_episode_id = _paper_episode_id(episode_id)
    source = _benchmark_dataset_meta(episode_id)
    if source['benchmarkType'] == 'historical':
        require_paper_files(PAPER_EPISODES_DIR, [paper_episode_id])

    agent_payloads, skipped_agents = _build_agents(agent_names)
    results = {}
    replay_info = {}
    historical_rows = {}
    if source['benchmarkType'] == 'historical' and agent_payloads:
        historical_rows = run_historical_agents_isolated(
            episode_id=paper_episode_id,
            episode_path=PAPER_EPISODES_DIR / paper_episode_id,
            agent_names=[name for name, _agent, _status in agent_payloads],
            bankroll=bankroll,
            stop_loss_config=stop_loss_config,
        )
    for agent_name, agent, llm_status in agent_payloads:
        if source['benchmarkType'] == 'historical':
            row = historical_rows[agent_name]
        else:
            row = run_episode_agent_synthetic(
                episode_id=paper_episode_id,
                agent=agent,
                bankroll=bankroll,
                stop_loss_config=stop_loss_config,
                synthetic_steps=SYNTHETIC_REPLAY_STEPS,
                decision_cadence_seconds=300,
                equity_sample_seconds=60,
            )

        if agent_name == 'LLMAgent':
            status = llm_status or _llm_status(force_refresh=True)
            row['provider'] = status.get('provider', '')
            row['model'] = status.get('model', '')
            row['backend'] = status.get('backend', '')

        row['benchmark_type'] = source['benchmarkType']

        if not replay_info:
            replay_info = {
                'startTimestamp': row.get('start_timestamp', ''),
                'endTimestamp': row.get('end_timestamp', ''),
                'marketRowsUsed': row.get('market_rows_used', 0),
                'sampleMarket': row.get('sample_market') or {},
                'metadata': row.get('metadata') or {},
            }
        results[agent_name] = {
            'P&L (USD)': row['pnl'],
            'P&L (₹)': row['pnl'],
            'Return (%)': row['return_pct'],
            'Max Drawdown (%)': row['max_dd'],
            'Sharpe Ratio': row['sharpe'],
            'Fees Paid (USD)': row['fees'],
            'Fees Paid (₹)': row['fees'],
            'Fill Rate (%)': row['fill_rate'],
            'Total Trades': row['trade_count'],
            'Contracts Traded': row['contracts_traded'],
            'Orders Placed': row['orders_placed'],
            'Rejected Orders': row['rejected_orders'],
            'Final Equity (USD)': row['final_equity'],
            'Final Equity (₹)': row['final_equity'],
            'Current Cash (USD)': row['final_equity'],
            'Current Cash (₹)': row['final_equity'],
            'Current Cash': row['final_equity'],
            'Current Position': 0,
            'Unrealized PnL': 0,
            'Realized PnL': row['pnl'],
            'Current Exposure': 0,
            'Pending Orders': 0,
            'Filled Orders': row.get('trade_count', 0),
            'Decision Count': row.get('decision_count', 0),
            'LLM Model Calls': row.get('llm_model_calls', 0),
            'LLM Invalid Responses': row.get('llm_invalid_responses', 0),
            'LLM Risk Rejected Actions': row.get('llm_risk_rejected_actions', 0),
            'LLM Runtime Status': row.get('agent_runtime_status', 'ready'),
            'LLM Fallback Reason': row.get('llm_fallback_reason'),
            'Stop Loss Triggered': row.get('stop_loss_triggered', 0),
            'Trades Closed by Stop Loss': row.get('stop_loss_triggered', 0),
            'Capital Protected': 0,
            'Average Loss per Stop Loss': 0,
            'Maximum Risk Saved': 0,
            'benchmarkType': row.get('benchmark_type', source['benchmarkType']),
            'provider': row.get('provider', ''),
            'model': row.get('model', ''),
            'backend': row.get('backend', ''),
            'stop_loss_markers': row.get('stop_loss_markers', []),
            'equity_history': [],
            'signals': [
                {
                    'type': signal['side'].lower(),
                    'price': signal['price'],
                    'entryPrice': signal['price'],
                    'exitPrice': None,
                    'stopLossPrice': None,
                    'exitReason': signal['order_type'],
                    'explanation': signal['order_type'],
                    'time': f"T{idx + 1}",
                    'pnl': row['pnl'],
                    'qty': signal['qty'],
                    'orderType': signal['order_type'],
                }
                for idx, signal in enumerate(row.get('signals', []))
            ],
        }
    source.setdefault('skippedAgents', skipped_agents)
    source.setdefault('episode', episode)
    source.setdefault('episodeName', episode['name'])
    source.setdefault('ticker', episode['ticker'])
    return {
        'results': results,
        'source': {
            **source,
            'episodeId': paper_episode_id,
            'requiredFiles': list(PAPER_EPISODE_FILES),
            'sourcePath': str(PAPER_EPISODES_DIR / paper_episode_id) if source['benchmarkType'] == 'historical' else '',
            **replay_info,
        },
    }


def _password_hash(password):
    if isinstance(password, str):
        password = password.encode("utf-8")
    if bcrypt is None:
        raise RuntimeError("bcrypt is required by app authentication helpers")
    return bcrypt.hashpw(password, bcrypt.gensalt()).decode("utf-8")


def _password_verify(password, digest):
    if not digest:
        return False
    try:
        if bcrypt is None:
            raise RuntimeError("bcrypt is required by app authentication helpers")
        return bcrypt.checkpw(password.encode("utf-8"), digest.encode("utf-8"))
    except ValueError:
        return False


def _public_user(user):
    return {
        'name': user['name'],
        'email': user['email'],
        'phone': user.get('phone', ''),
        'verified': bool(user.get('verified')),
        'guest': bool(user.get('guest')),
    }


def _create_session(user):
    token = secrets.token_urlsafe(32)
    SESSIONS[token] = {'email': user['email'], 'createdAt': time.time()}
    return token


def _auth_user():
    header = request.headers.get('Authorization', '')
    token = header.replace('Bearer ', '', 1).strip()
    session = SESSIONS.get(token)
    if not session:
        return None
    return USERS_BY_EMAIL.get(session['email'])


def _auth_error(message, status=400):
    return jsonify({'error': message}), status


def _send_email_code(email, code):
    host = os.environ.get('SMTP_HOST')
    user = os.environ.get('SMTP_USERNAME')
    password = os.environ.get('SMTP_PASSWORD')
    sender = os.environ.get('SMTP_FROM', user or '')
    port = int(os.environ.get('SMTP_PORT', '587'))
    if not host or not user or not password or not sender:
        return False, 'SMTP credentials are not configured.'

    msg = EmailMessage()
    msg['Subject'] = 'PredictionBench verification code'
    msg['From'] = sender
    msg['To'] = email
    msg.set_content(f'Your PredictionBench verification code is {code}. It expires in 15 minutes.')

    with smtplib.SMTP(host, port, timeout=10) as smtp:
        smtp.starttls()
        smtp.login(user, password)
        smtp.send_message(msg)
    return True, 'Email sent.'


def _send_sms_code(phone, code):
    sid = os.environ.get('TWILIO_ACCOUNT_SID')
    token = os.environ.get('TWILIO_AUTH_TOKEN')
    from_number = os.environ.get('TWILIO_FROM_NUMBER')
    if not sid or not token or not from_number:
        return False, 'Twilio credentials are not configured.'

    payload = parse.urlencode({
        'From': from_number,
        'To': phone,
        'Body': f'Your PredictionBench verification code is {code}. It expires in 15 minutes.',
    }).encode()
    req = urlrequest.Request(
        f'https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json',
        data=payload,
        method='POST',
    )
    auth = f'{sid}:{token}'.encode()
    import base64
    req.add_header('Authorization', 'Basic ' + base64.b64encode(auth).decode())
    req.add_header('Content-Type', 'application/x-www-form-urlencoded')
    with urlrequest.urlopen(req, timeout=10) as resp:
        if resp.status >= 300:
            return False, f'Twilio returned HTTP {resp.status}.'
    return True, 'SMS sent.'


def _deliver_verification_code(email, phone, code):
    delivery = {'emailSent': False, 'smsSent': False, 'messages': []}
    try:
        delivery['emailSent'], msg = _send_email_code(email, code)
        delivery['messages'].append(msg)
    except Exception as exc:
        delivery['messages'].append(f'Email failed: {exc}')
    try:
        delivery['smsSent'], msg = _send_sms_code(phone, code)
        delivery['messages'].append(msg)
    except Exception as exc:
        delivery['messages'].append(f'SMS failed: {exc}')
    return delivery


@app.route('/api/auth/signup', methods=['POST'])
@app.route('/signup', methods=['POST'])
def auth_signup():
    data = request.json or {}
    name = str(data.get('name', '')).strip()
    email = str(data.get('email', '')).strip().lower()
    phone = str(data.get('phone', '')).strip()
    password = str(data.get('password', ''))
    accepted_terms = bool(data.get('acceptedTerms'))

    if len(name) < 2:
        return _auth_error('Enter your full name.')
    if not EMAIL_RE.match(email):
        return _auth_error('Enter a valid email address.')
    if len(re.sub(r'\D', '', phone)) < 10:
        return _auth_error('Enter a valid mobile number.')
    if len(password) < 8:
        return _auth_error('Password must be at least 8 characters.')
    if not accepted_terms:
        return _auth_error('Accept the Terms, Privacy Policy, and disclaimer to continue.')
    if email in USERS_BY_EMAIL and not USERS_BY_EMAIL[email].get('guest'):
        return _auth_error('An account already exists for this email.', 409)

    code = f'{secrets.randbelow(900000) + 100000}'
    VERIFICATIONS[email] = {
        'code': code,
        'expiresAt': time.time() + 15 * 60,
        'user': {
            'name': name,
            'email': email,
            'phone': phone,
            'passwordHash': _password_hash(password),
            'verified': False,
            'guest': False,
        },
    }
    delivery = _deliver_verification_code(email, phone, code)
    delivered = delivery['emailSent'] or delivery['smsSent']
    message = (
        f"Verification code sent to {'email' if delivery['emailSent'] else ''}{' and ' if delivery['emailSent'] and delivery['smsSent'] else ''}{'SMS' if delivery['smsSent'] else ''}."
        if delivered else
        'Demo verification code generated. Configure SMTP/Twilio credentials to send codes to Gmail or mobile.'
    )
    payload = {'ok': True, 'message': message, 'delivery': delivery}
    if not delivered:
        payload['demoVerificationCode'] = code
    return jsonify(payload)


@app.route('/api/auth/verify', methods=['POST'])
def auth_verify():
    data = request.json or {}
    email = str(data.get('email', '')).strip().lower()
    code = str(data.get('code', '')).strip()
    pending = VERIFICATIONS.get(email)

    if not pending:
        return _auth_error('Create an account first.')
    if pending['expiresAt'] < time.time():
        VERIFICATIONS.pop(email, None)
        return _auth_error('Verification code expired. Please create the account again.')
    if code != pending['code']:
        return _auth_error('Incorrect verification code.')

    user = pending['user']
    user['verified'] = True
    USERS_BY_EMAIL[email] = user
    _save_users()
    VERIFICATIONS.pop(email, None)
    token = _create_session(user)
    return jsonify({'ok': True, 'token': token, 'user': _public_user(user)})


@app.route('/api/auth/signin', methods=['POST'])
@app.route('/login', methods=['POST'])
def auth_signin():
    data = request.json or {}
    email = str(data.get('email', '')).strip().lower()
    password = str(data.get('password', ''))

    if not EMAIL_RE.match(email):
        return _auth_error('Enter a valid email address.')
    if len(password) < 8:
        return _auth_error('Password must be at least 8 characters.')

    user = USERS_BY_EMAIL.get(email)

    if DEMO_AUTH:
        if not user or user.get('guest'):
            user = {
                'name': email.split('@')[0] or 'Demo User',
                'email': email,
                'phone': '',
                'passwordHash': _password_hash(password),
                'verified': True,
                'guest': False,
                'demo': True,
            }
            USERS_BY_EMAIL[email] = user
            _save_users()
        elif user.get('passwordHash') != _password_hash(password):
            user['passwordHash'] = _password_hash(password)
            user['verified'] = True
            user['demo'] = True
            _save_users()
    else:
        if not user or user.get('guest') or not _password_verify(password, user.get('passwordHash')):
            return _auth_error('Invalid email or password.', 401)
        if not user.get('verified'):
            return _auth_error('Please verify your account before signing in.', 403)

    token = _create_session(user)
    return jsonify({'ok': True, 'token': token, 'user': _public_user(user), 'demoAuth': DEMO_AUTH})


@app.route('/api/auth/guest', methods=['POST'])
@app.route('/guest', methods=['POST'])
def auth_guest():
    token_id = secrets.token_hex(4)
    email = f'guest-{token_id}@predictionbench.local'
    user = {
        'name': 'Guest Client',
        'email': email,
        'phone': '',
        'passwordHash': '',
        'verified': False,
        'guest': True,
    }
    USERS_BY_EMAIL[email] = user
    token = _create_session(user)
    return jsonify({'ok': True, 'token': token, 'user': _public_user(user)})


@app.route('/api/auth/me', methods=['GET'])
def auth_me():
    user = _auth_user()
    if not user:
        return _auth_error('Not authenticated.', 401)
    return jsonify({'ok': True, 'user': _public_user(user)})


@app.route('/api/auth/logout', methods=['POST'])
def auth_logout():
    header = request.headers.get('Authorization', '')
    token = header.replace('Bearer ', '', 1).strip()
    if token:
        SESSIONS.pop(token, None)
    return jsonify({'ok': True})



@app.route('/api/polymarket-metrics', methods=['GET'])
def paper_data_metrics():
    required = list(PAPER_EPISODE_FILES)
    files = []
    all_available = True
    for episode_id in [episode['ticker'] for episode in EPISODES.values()]:
        episode_path = PAPER_EPISODES_DIR / episode_id
        missing = [name for name in required if not (episode_path / name).exists()]
        all_available = all_available and not missing
        files.append({
            'name': episode_id,
            'rows': len(required) - len(missing),
            'required': required,
            'missing': missing,
        })
    return jsonify({
        'source': 'PredictionMarketBench paper episodes',
        'filesAvailable': all_available,
        'snapshotDate': '2026-01-28',
        'metrics': {
            'eventCount': len(EPISODES),
            'marketCount': len(EPISODES),
            'totalVolumeUsd': 0,
            'totalLiquidityUsd': 0,
            'dailyVolumeUsd': 0,
            'historyStart': '2026-01',
            'historyEnd': '2026-01',
            'averageMarketsPerEvent': 1.0,
            'mostActiveCategory': 'Paper benchmark episodes',
        },
        'topCategories': [{'name': 'PredictionMarketBench'}],
        'files': files,
    })


@app.route('/api/simulate', methods=['POST'])
def simulate():
    try:
        if SIMULATOR_IMPORT_ERROR is not None:
            return jsonify({'error': f'Missing simulator dependency: {SIMULATOR_IMPORT_ERROR.name}'}), 500

        data = request.json or {}
        episode_id = data.get('episode', 'bitcoin')
        agents_dict = data.get('agents', {'bb': True, 'llm': _llm_ready(), 'rnd': True})

        if episode_id not in EPISODES:
            episode_id = 'bitcoin'

        episode = EPISODES[episode_id]
        bankroll = _number(data.get('bankroll'), 50000, min_value=1000)
        price_min = _number(data.get('priceMin'), 40000)
        price_max = _number(data.get('priceMax'), 100000)
        if price_max <= price_min:
            price_min, price_max = 40000, 100000

        stop_loss_payload = data.get('stopLoss') or {}
        stop_loss_type = str(stop_loss_payload.get('type', 'percentage')).lower()
        if stop_loss_type not in ('percentage', 'fixed'):
            stop_loss_type = 'percentage'
        stop_loss_value = _number(stop_loss_payload.get('value'), 0, min_value=0)
        if stop_loss_type == 'percentage':
            stop_loss_value = min(stop_loss_value, 99.0)
        stop_loss_enabled = bool(stop_loss_payload.get('enabled')) and stop_loss_value > 0
        stop_loss_config = {
            'enabled': stop_loss_enabled,
            'type': stop_loss_type,
            'value': stop_loss_value,
            'displayValue': stop_loss_value,
        }
        engine_stop_loss_config = dict(stop_loss_config)
        if stop_loss_enabled and stop_loss_type == 'fixed':
            engine_stop_loss_config['value'] = _ui_price_to_signal(stop_loss_value, price_min, price_max)

        requested_agents = _requested_agent_names(agents_dict)
        if not requested_agents:
            return jsonify({'error': 'Select at least one agent to run a simulation.'}), 400
        paper_run = _run_paper_replay(
            episode_id,
            requested_agents,
            bankroll,
            stop_loss_config=engine_stop_loss_config,
        )
        results = paper_run['results']
        data_source = paper_run['source']

        formatted_results = {'episode': episode_id, 'agents': {}, 'stopLoss': stop_loss_config, 'dataSource': data_source}

        best_agent_name = None
        best_agent_pnl = None

        for agent_name, agent_data in results.items():
            pnl = _money_value(agent_data, 'P&L')
            if best_agent_pnl is None or pnl > best_agent_pnl:
                best_agent_name = agent_name
                best_agent_pnl = pnl
            formatted_results['agents'][agent_name] = {
                'pnl': pnl,
                'return': float(agent_data['Return (%)']),
                'maxDrawdown': float(agent_data['Max Drawdown (%)']),
                'sharpe': float(agent_data.get('Sharpe Ratio', 0)),
                'feesPaid': _money_value(agent_data, 'Fees Paid'),
                'fillRate': float(agent_data.get('Fill Rate (%)', 100)),
                'trades': int(agent_data['Total Trades']),
                'contractsTraded': int(agent_data.get('Contracts Traded', 0)),
                'ordersPlaced': int(agent_data.get('Orders Placed', 0)),
                'rejectedOrders': int(agent_data.get('Rejected Orders', 0)),
                'finalEquity': _money_value(agent_data, 'Final Equity'),
                'currentCash': _money_value(agent_data, 'Current Cash', agent_data.get('Final Equity (USD)', 0.0)),
                'currentPosition': int(agent_data.get('Current Position', 0)),
                'unrealizedPnl': float(agent_data.get('Unrealized PnL', 0)),
                'realizedPnl': _money_value(agent_data, 'Realized PnL', default=agent_data.get('P&L (USD)', agent_data.get('P&L (₹)', 0.0))),
                'currentExposure': float(agent_data.get('Current Exposure', 0)),
                'pendingOrders': int(agent_data.get('Pending Orders', 0)),
                'filledOrders': int(agent_data.get('Filled Orders', agent_data['Total Trades'])),
                'decisionCount': int(agent_data.get('Decision Count', 0)),
                'llmCalls': int(agent_data.get('Decision Count', 0)) if agent_name == 'LLMAgent' else 0,
                'stopLossTriggered': int(agent_data.get('Stop Loss Triggered', 0)),
                'tradesClosedByStopLoss': int(agent_data.get('Trades Closed by Stop Loss', 0)),
                'capitalProtected': float(agent_data.get('Capital Protected', 0)),
                'averageLossPerStopLoss': float(agent_data.get('Average Loss per Stop Loss', 0)),
                'maximumRiskSaved': float(agent_data.get('Maximum Risk Saved', 0)),
                'stopLossMarkers': [
                    {
                        **marker,
                        'price': _signal_price(marker.get('price', 0), price_min, price_max),
                        'marketPrice': _signal_price(marker.get('marketPrice', marker.get('price', 0)), price_min, price_max),
                        'entryPrice': _signal_price(marker.get('entryPrice', marker.get('price', 0)), price_min, price_max),
                    }
                    for marker in agent_data.get('stop_loss_markers', [])
                ],
                'stopLossConfig': stop_loss_config,
                'equityHistory': [float(value) for value in agent_data.get('equity_history', [])],
                'signals': [
                    {
                        'type': signal['type'],
                        'price': _signal_price(signal['price'], price_min, price_max),
                        'entryPrice': _signal_price(signal.get('entryPrice', signal['price']), price_min, price_max),
                        'exitPrice': _signal_price(signal['exitPrice'], price_min, price_max) if signal.get('exitPrice') is not None else None,
                        'stopLossPrice': _signal_price(signal['stopLossPrice'], price_min, price_max) if signal.get('stopLossPrice') is not None else None,
                        'exitReason': signal.get('exitReason', 'Manual Exit'),
                        'explanation': signal.get('explanation'),
                        'time': signal['time'],
                        'pnl': float(signal['pnl']),
                        'qty': int(signal.get('qty', 0)),
                        'orderType': signal.get('orderType', 'market')
                    }
                    for signal in agent_data.get('signals', [])
                ]
            }
            formatted_results['agents'][agent_name]['benchmarkType'] = agent_data.get('benchmark_type', data_source.get('benchmarkType'))
            formatted_results['agents'][agent_name]['provider'] = agent_data.get('provider', '')
            formatted_results['agents'][agent_name]['model'] = agent_data.get('model', '')
            formatted_results['agents'][agent_name]['backend'] = agent_data.get('backend', '')
            formatted_results['agents'][agent_name]['llmCalls'] = int(
                agent_data.get('LLM Model Calls', agent_data.get('Decision Count', 0))
            ) if agent_name == 'LLMAgent' else 0
            if agent_name == 'LLMAgent':
                formatted_results['agents'][agent_name]['llmRuntimeStatus'] = agent_data.get('LLM Runtime Status', 'ready')
                formatted_results['agents'][agent_name]['llmFallbackReason'] = agent_data.get('LLM Fallback Reason')

        formatted_results['bestAgent'] = best_agent_name
        formatted_results['bestPnl'] = best_agent_pnl
        return jsonify(formatted_results)

    except HistoricalReplayError as e:
        app.logger.error('Simulation replay error: %s\n%s', e, traceback.format_exc())
        return jsonify({'error': str(e), 'dataSource': {'kind': 'paper_historical_replay', 'filesAvailable': False}}), 503
    except Exception as e:
        app.logger.error('Simulation backend error: %s\n%s', e, traceback.format_exc())
        return jsonify({'error': str(e), 'type': e.__class__.__name__}), 500

METRIC_DIRECTIONS = {
    'pnl': 'higher',
    'return': 'higher',
    'sharpe': 'higher',
    'trades': 'closer',
    'fillRate': 'higher',
    'maxDrawdown': 'lower',
    'feesPaid': 'lower',
}


def _metric_match(metric, actual, expected):
    direction = METRIC_DIRECTIONS.get(metric, 'closer')
    scale = max(abs(expected), 1.0)
    if direction == 'higher':
        if actual >= expected:
            return 100.0
        return max(0.0, 100.0 * (actual / scale))
    if direction == 'lower':
        if actual <= expected:
            return 100.0
        return max(0.0, 100.0 * (expected / max(abs(actual), 1.0)))
    return max(0.0, 100.0 * (1.0 - abs(actual - expected) / scale))



def _benchmark_agent_names():
    return ['BollingerBands', 'LLMAgent', 'RandomAgent']


def _can_compare_to_paper(source):
    validation = source.get('validation', {})
    return (
        source.get('benchmarkType') == 'historical'
        and bool(validation.get('filesAvailable'))
        and bool(validation.get('settlementExists'))
        and bool(validation.get('metadataExists'))
        and bool(validation.get('feeConfigOk'))
    )


def _compare_to_paper(results):
    comparisons = {}
    all_scores = []
    for agent_name, paper in PAPER_METRICS.items():
        actual_raw = results.get(agent_name)
        if not actual_raw:
            continue
        actual = {
            'pnl': _record_number(actual_raw, 'P&L (USD)', 'P&L (₹)', 'P&L', 'pnl'),
            'return': _record_number(actual_raw, 'Return (%)', 'return_pct'),
            'maxDrawdown': _record_number(actual_raw, 'Max Drawdown (%)', 'max_drawdown', 'max_dd'),
            'sharpe': _record_number(actual_raw, 'Sharpe Ratio', 'sharpe'),
            'trades': int(_record_number(actual_raw, 'Total Trades', 'trade_count')),
            'feesPaid': _record_number(actual_raw, 'Fees Paid (USD)', 'Fees Paid (₹)', 'Fees Paid', 'fees'),
            'fillRate': _record_number(actual_raw, 'Fill Rate (%)', 'fill_rate', default=100),
        }
        metric_scores = {
            metric: round(_metric_match(metric, actual[metric], expected), 2)
            for metric, expected in paper.items()
        }
        agent_score = sum(metric_scores.values()) / len(metric_scores)
        all_scores.append(agent_score)
        comparisons[agent_name] = {
            'paper': paper,
            'project': actual,
            'metricMatch': metric_scores,
            'overallMatch': round(agent_score, 2),
        }

    overall = sum(all_scores) / len(all_scores) if all_scores else 0.0
    return {'overallMetricMatch': round(overall, 2), 'agents': comparisons}



@app.route('/api/research-validation', methods=['GET', 'POST'])
def research_validation():
    try:
        if SIMULATOR_IMPORT_ERROR is not None:
            return jsonify({'error': f'Missing simulator dependency: {SIMULATOR_IMPORT_ERROR.name}'}), 500

        data = request.json or {} if request.method == 'POST' else request.args
        episode_id = data.get('episode', 'bitcoin')
        if episode_id not in EPISODES:
            episode_id = 'bitcoin'

        episode = EPISODES[episode_id]
        bankroll = _number(data.get('bankroll'), 1000, min_value=1000)
        replay = _run_paper_replay(episode_id, _benchmark_agent_names(), bankroll)
        source = replay['source']
        results = replay['results']
        if not _can_compare_to_paper(source):
            return jsonify({
                'episode': episode_id,
                'ticker': episode['ticker'],
                'bankroll': bankroll,
                'benchmarkType': source.get('benchmarkType', 'historical'),
                'paperComparisonUnavailable': True,
                'comparison': {'overallMetricMatch': 0.0, 'agents': {}},
                'comparisonReason': 'Synthetic replay or incomplete historical dataset can not be compared against paper metrics.',
                'dataSource': source,
            })

        return jsonify({
            'episode': episode_id,
            'ticker': episode['ticker'],
            'bankroll': bankroll,
            'benchmarkType': source.get('benchmarkType', 'historical'),
            'dataSource': source,
            'accuracyDefinition': 'Average percent similarity between project metrics and the research-paper metric table; this is not classification accuracy.',
            'comparison': _compare_to_paper(results),
        })
    except HistoricalReplayError as e:
        return jsonify({'error': str(e), 'dataSource': {'kind': 'paper_historical_replay', 'filesAvailable': False}}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def _agent_metrics(agent_data):
    return {
        'pnl': _money_value(agent_data, 'P&L'),
        'return': float(agent_data['Return (%)']),
        'maxDrawdown': float(agent_data['Max Drawdown (%)']),
        'sharpe': float(agent_data.get('Sharpe Ratio', 0)),
        'feesPaid': _money_value(agent_data, 'Fees Paid'),
        'fillRate': float(agent_data.get('Fill Rate (%)', 100)),
        'trades': int(agent_data['Total Trades']),
        'contractsTraded': int(agent_data.get('Contracts Traded', 0)),
        'ordersPlaced': int(agent_data.get('Orders Placed', 0)),
        'rejectedOrders': int(agent_data.get('Rejected Orders', 0)),
        'finalEquity': _money_value(agent_data, 'Final Equity'),
    }


def _benchmark_episode(episode_id, bankroll):
    episode = EPISODES[episode_id]
    agent_names = _benchmark_agent_names()
    replay = _run_paper_replay(episode_id, agent_names, bankroll)
    raw_results = replay['results']
    metrics = {name: _agent_metrics(agent_data) for name, agent_data in raw_results.items()}
    tie_priority = {'LLMAgent': 2, 'BollingerBands': 1, 'RandomAgent': 0}
    best_agent, best_metrics = max(
        metrics.items(),
        key=lambda item: (item[1]['pnl'], tie_priority.get(item[0], 0)),
    )
    return {
        'id': episode_id,
        'name': episode['name'],
        'ticker': episode['ticker'],
        'days': episode['days'],
        'bestAgent': best_agent,
        'bestPnl': best_metrics['pnl'],
        'bestReturn': best_metrics['return'],
        'agents': metrics,
        'benchmarkType': replay['source'].get('benchmarkType', 'historical'),
        'dataSource': replay['source'],
    }


@app.route('/api/benchmark-summary', methods=['GET', 'POST'])
def benchmark_summary():
    try:
        if SIMULATOR_IMPORT_ERROR is not None:
            return jsonify({'error': f'Missing simulator dependency: {SIMULATOR_IMPORT_ERROR.name}'}), 500

        data = request.json or {} if request.method == 'POST' else request.args
        bankroll = _number(data.get('bankroll'), 1000, min_value=1000)
        requested = data.get('episodes')
        if isinstance(requested, str):
            requested = [episode.strip() for episode in requested.split(',') if episode.strip()]
        episode_ids = [episode_id for episode_id in (requested or EPISODES.keys()) if episode_id in EPISODES]
        if not episode_ids:
            episode_ids = list(EPISODES.keys())

        episodes = [_benchmark_episode(episode_id, bankroll) for episode_id in episode_ids]
        aggregate = {}
        data_sources = {}
        for episode in episodes:
            data_sources[episode['id']] = episode.get('dataSource', {})
            for agent_name, metrics in episode['agents'].items():
                row = aggregate.setdefault(agent_name, {
                    'episodesWon': 0,
                    'totalPnl': 0.0,
                    'averageReturn': 0.0,
                    'averageSharpe': 0.0,
                    'maxDrawdown': 0.0,
                    'feesPaid': 0.0,
                    'trades': 0,
                    'rejectedOrders': 0,
                    'episodeCount': 0,
                })
                row['episodeCount'] += 1
                row['totalPnl'] += metrics['pnl']
                row['averageReturn'] += metrics['return']
                row['averageSharpe'] += metrics['sharpe']
                row['maxDrawdown'] = max(row['maxDrawdown'], metrics['maxDrawdown'])
                row['feesPaid'] += metrics['feesPaid']
                row['trades'] += metrics['trades']
                row['rejectedOrders'] += metrics['rejectedOrders']
                if episode['bestAgent'] == agent_name:
                    row['episodesWon'] += 1

        for row in aggregate.values():
            count = max(row.pop('episodeCount'), 1)
            row['totalPnl'] = round(row['totalPnl'], 2)
            row['averageReturn'] = round(row['averageReturn'] / count, 2)
            row['averageSharpe'] = round(row['averageSharpe'] / count, 2)
            row['maxDrawdown'] = round(row['maxDrawdown'], 2)
            row['feesPaid'] = round(row['feesPaid'], 2)

        tie_priority = {'LLMAgent': 2, 'BollingerBands': 1, 'RandomAgent': 0}
        overall_best_agent, overall_best = max(
            aggregate.items(),
            key=lambda item: (
                item[1]['episodesWon'],
                item[1]['totalPnl'],
                tie_priority.get(item[0], 0),
            ),
        )
        return jsonify({
            'bankroll': bankroll,
            'episodeCount': len(episodes),
            'overallBestAgent': overall_best_agent,
            'overallBest': overall_best,
            'agents': aggregate,
            'episodes': episodes,
            'dataSources': data_sources,
            'benchmarkTypes': sorted({episode.get('benchmarkType', 'historical') for episode in episodes}),
        })
    except HistoricalReplayError as e:
        return jsonify({'error': str(e), 'dataSource': {'kind': 'paper_historical_replay', 'filesAvailable': False}}), 503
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
    status = _llm_status(force_refresh=True)
    return jsonify({
        'agents': [
            {'id': 'bb', 'name': 'Bollinger Bands', 'description': 'Mean-reversion strategy using statistical bands', 'default': True},
            {
                'id': 'llm',
                'name': 'LLM Agent',
                'description': f"{status.get('provider', 'Unknown')} agent using {status.get('backend', 'Unknown')} [{status.get('model', 'Not configured')}]",
                'default': _llm_ready(),
                'provider': status.get('provider', 'Unknown'),
                'backend': status.get('backend', 'Unknown'),
                'model': status.get('model', ''),
                'configured': _llm_ready(),
            },
            {'id': 'rnd', 'name': 'Random Agent', 'description': 'Baseline random agent for comparison', 'default': True},
        ]
    })

if __name__ == '__main__':
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', '5000'))
    debug = os.environ.get('FLASK_DEBUG', '0').lower() not in {'0', 'false', 'no'}
    print('🚀 Starting Trading Simulator Backend...')
    print(f'📊 Website: http://{host}:{port}')
    print('⚠️  Press Ctrl+C to stop')
    app.run(debug=debug, host=host, port=port)
