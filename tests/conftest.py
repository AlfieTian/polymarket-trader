"""Global test isolation: never use live state, keys, or network."""
import socket
from pathlib import Path
import pytest

@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch):
    for key in ('POLYMARKET_PRIVATE_KEY','POLYMARKET_WALLET_ADDRESS','POLYMARKET_API_KEY',
                'POLYMARKET_API_SECRET','POLYMARKET_API_PASSPHRASE','OPENAI_API_KEY','ANTHROPIC_API_KEY'):
        monkeypatch.setenv(key, '')
    from src.risk import risk_manager
    from src.strategy import performance_tracker
    from src.execution import position_manager
    monkeypatch.setattr(risk_manager, '_RISK_STATE_FILE', tmp_path/'risk_state.json')
    monkeypatch.setattr(risk_manager, '_TRADE_HISTORY_FILE', tmp_path/'trade_history.json')
    monkeypatch.setattr(performance_tracker, 'HISTORY_FILE', tmp_path/'trade_history.json')
    for name in ('STATE_FILE', '_STATE_FILE'):
        if hasattr(position_manager, name):
            monkeypatch.setattr(position_manager, name, tmp_path/'positions_state.json')
    monkeypatch.chdir(tmp_path)
    def no_network(*args, **kwargs):
        raise RuntimeError('Network disabled in offline tests')
    monkeypatch.setattr(socket, 'create_connection', no_network)
    original_connect = socket.socket.connect
    def guarded_connect(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError('Network disabled in offline tests')
        return original_connect(sock, address)
    monkeypatch.setattr(socket.socket, 'connect', guarded_connect)
