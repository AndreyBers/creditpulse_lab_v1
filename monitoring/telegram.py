"""Передача уведомлений через curl без записи токена в журнал и аргументы процесса."""
from datetime import datetime
import math
import json
import logging
import os
import subprocess
import re

log = logging.getLogger(__name__)


def curl_command(proxy):
    return ['curl.exe' if os.name == 'nt' else 'curl', '-q', '--silent', '--show-error', '--fail', '--max-time', '20',
            '--proxy', proxy or '', '--noproxy', '' if proxy else '*', '--config', '-']


RECOVERY = {
    'DataDrift': 'Алерт дрифта снят',
    'PredictionDrift': 'Алерт дрифта прогнозов снят',
    'ModelF1Low': 'Алерт снижения F1 снят',
    'ServingMismatch': 'Алерт расхождения прогнозов снят',
    'FairnessViolation': 'Алерт нарушения равенства прогнозов снят',
    'FairnessUnavailable': 'Алерт недоступности оценки предвзятости снят',
    'MonitorUnavailable': 'Алерт недоступности мониторинга снят',
}


def number(value):
    return f'{value:.6f}' if isinstance(value, (int, float)) and math.isfinite(value) else 'недоступно'


def current_details(alert, snapshot):
    if not snapshot:
        return 'Текущий замер: недоступен'
    labels = alert.get('labels', {})
    if labels.get('job', 'ml-monitor') != 'ml-monitor' or labels.get('instance', '127.0.0.1:8000') != '127.0.0.1:8000':
        return 'Текущий замер: недоступен для этого источника'
    name = labels.get('alertname')
    current, cfg = snapshot['current'], snapshot['config']
    if name in ('DataDrift', 'PredictionDrift'):
        feature = labels.get('feature')
        from .drift import psi_thresholds
        lines = [f'Текущий PSI: {number(snapshot["drift"]["psi"].get(feature))}',
                 f'Текущий порог PSI: {number(psi_thresholds(cfg).get(feature, cfg["psi"]))}']
    elif name == 'ModelF1Low':
        lines = [f'Текущая F1: {number(current.get("f1"))}', f'Текущий порог F1: {number(snapshot.get("f1_threshold"))}']
    elif name == 'FairnessViolation':
        lines = [f'Текущее симметричное отношение: {number(current.get("parity"))}',
                 f'Текущий нижний порог: {number(cfg.get("fairness_min"))}', f'Текущий DI: {number(current.get("di"))}']
    elif name == 'ServingMismatch':
        lines = [f'Текущая доля измененных решений: {number(snapshot.get("diagnosis", {}).get("serving_flip_rate"))}', 'Порог доли: 0.100000']
    elif name == 'FairnessUnavailable':
        lines = [f'Оценка предвзятости доступна: {"да" if current.get("fairness_valid") else "нет"}']
    elif name == 'MonitorUnavailable':
        lines = ['Мониторинг отвечает; получен актуальный расчет']
    else:
        return 'Текущий замер: недоступен для этого правила'
    stamp = datetime.fromtimestamp(snapshot['timestamp']).astimezone().isoformat(timespec='seconds')
    return '\n'.join([*lines, f'Время текущего расчета: {stamp}', f'Расчет: {snapshot["batch_id"]}'])


def message(alert, snapshot=None):
    labels, annotations = alert.get('labels', {}), alert.get('annotations', {})
    name = labels.get('alertname', 'Мониторинг')
    status = {'firing': 'Активен', 'resolved': 'Восстановлен'}.get(alert.get('status'), alert.get('status', 'Неизвестен'))
    summary = annotations.get('summary', '')
    detail = annotations.get('description', '')
    if alert.get('status') == 'resolved':
        summary = RECOVERY.get(name, 'Алерт снят')
        # Снятие алерта и текущий расчет не обязательно относятся к одному моменту.
        previous = 'Последние данные активного алерта (не текущий замер):\n' + detail if detail else ''
        try:
            now = current_details(alert, snapshot)
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            now = 'Текущий замер: недоступен'
        detail = '\n'.join(filter(None, (previous, now)))
    return f'{status}: {name}\n{summary}\n{detail}'


def notification_parts(messages, limit=4000):
    """Разделение длинного уведомления без потери отдельных алертов."""
    part = ''
    for message_text in messages:
        for start in range(0, len(message_text), limit):
            fragment = message_text[start:start + limit]
            combined = part + '\n\n' + fragment if part else fragment
            if len(combined) > limit:
                yield part
                part = fragment
            else:
                part = combined
    if part:
        yield part


def notify(payload, run=subprocess.run, snapshot=None):
    token = os.getenv('TELEGRAM_BOT_TOKEN', '').strip()
    chat = os.getenv('TELEGRAM_CHAT_ID', '').strip()
    proxy = os.getenv('LOCAL_PROXY', '').strip()
    alerts = payload.get('alerts', [])
    if not alerts:
        raise ValueError('Нет уведомлений')
    messages = [message(a, snapshot) for a in alerts]
    text = '\n\n'.join(messages)
    if not token and not chat:
        log.warning('Telegram: тестовый режим без отправки: %s', text)
        return {'dry_run': True}
    if not re.fullmatch(r'\d+:[A-Za-z0-9_-]+', token) or not chat:
        raise ValueError('Неполные или недопустимые настройки Telegram')
    for part in notification_parts(messages):
        # Настройки curl передаем через stdin с сохранением Unicode.
        body = json.dumps({'chat_id': chat, 'text': part}, ensure_ascii=False)
        config = ('url = ' + json.dumps(f'https://api.telegram.org/bot{token}/sendMessage') + '\n'
                  'header = "Content-Type: application/json"\n'
                  'data-binary = ' + json.dumps(body, ensure_ascii=False) + '\n')
        result = run(curl_command(proxy), input=config.encode('utf-8'), capture_output=True, timeout=25)
        if result.returncode:
            raise RuntimeError(f'Ошибка curl при отправке в Telegram (код {result.returncode})')
        try:
            ok = json.loads(result.stdout).get('ok')
        except (ValueError, AttributeError):
            ok = False
        if ok is not True:
            raise RuntimeError('Telegram не подтвердил доставку')
    return {'dry_run': False}
