import hashlib
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time

import httpx
from fastapi import FastAPI, HTTPException
from dotenv import load_dotenv
from .telegram import notify

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
app = FastAPI(title='Передача уведомлений Alertmanager в Telegram')
STATE = Path('.runtime/notifier_events.sqlite3')
LOCK = threading.Lock()


def current_snapshot():
    """Получение свежего расчета без обращения к внешнему прокси."""
    try:
        with httpx.Client(trust_env=False, timeout=3) as client:
            health = client.get('http://127.0.0.1:8000/health')
            health.raise_for_status()
            response = client.get('http://127.0.0.1:8000/status')
            response.raise_for_status()
            data = response.json()
        age = time.time() - data['timestamp']
        if not 0 <= age <= max(180, 3 * data['config']['interval']):
            return None
        return data
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return None


def resolution_key(alert):
    # Повторные активные уведомления разрешены. Снятие одного инцидента отправляется один раз.
    if alert.get('status') != 'resolved' or not alert.get('startsAt') or not alert.get('labels'):
        return None
    identity = [alert['labels'], alert['startsAt']]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def deliver(payload):
    alerts = payload.get('alerts', [])
    if not alerts:
        raise ValueError('Нет уведомлений')
    if not any(a.get('status') == 'resolved' for a in alerts):
        result = notify(payload)
        if not result.get('dry_run'):
            log.info('Уведомление передано в Telegram; событий: %s', len(alerts))
        return result
    with LOCK:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(STATE)
        try:
            db.execute('CREATE TABLE IF NOT EXISTS resolved (key TEXT PRIMARY KEY, sent REAL NOT NULL)')
            db.execute('DELETE FROM resolved WHERE sent < ?', (time.time() - 7 * 86400,))
            pending, keys = [], set()
            for alert in alerts:
                key = resolution_key(alert)
                if key and (key in keys or db.execute('SELECT 1 FROM resolved WHERE key = ?', (key,)).fetchone()):
                    continue
                pending.append(alert)
                if key:
                    keys.add(key)
            if not pending:
                db.commit()
                return {'duplicates_skipped': len(alerts)}
            snapshot = current_snapshot() if any(a.get('status') == 'resolved' for a in pending) else None
            result = notify({**payload, 'alerts': pending}, snapshot=snapshot)
            if not result.get('dry_run'):
                db.executemany('INSERT OR IGNORE INTO resolved VALUES (?, ?)', [(key, time.time()) for key in keys])
            db.commit()
            if not result.get('dry_run'):
                log.info('Уведомление передано в Telegram; событий: %s', len(pending))
            return result
        finally:
            db.close()


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/webhook')
def webhook(payload: dict):
    try:
        return deliver(payload)
    except Exception as exc:
        log.error('Ошибка доставки в Telegram: %s', type(exc).__name__)
        raise HTTPException(503, 'Не удалось доставить уведомление')
