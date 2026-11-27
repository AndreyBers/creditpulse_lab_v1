import time
from pathlib import Path
import json

import httpx
import pytest
import yaml
from monitoring import notifier
from monitoring.service import config
from monitoring.telegram import message


def alert(feature='age', start='2026-11-27T06:00:00Z'):
    return dict(status='resolved', startsAt=start, labels=dict(alertname='DataDrift', feature=feature,
        job='ml-monitor', instance='127.0.0.1:8000'), annotations=dict(summary='Обнаружен дрифт',
        description='Значение PSI: 0.611697\nПорог PSI: 0.250000'))


def snapshot():
    return dict(timestamp=time.time(), batch_id='test-00001', config=config(),
        current=dict(f1=.849, parity=.951, di=1.051, fairness_valid=1), f1_threshold=.732215,
        drift=dict(psi=dict(age=.132446, target=0)), diagnosis=dict(serving_flip_rate=0))


def test_recovery_has_current_and_old_values(monkeypatch):
    monkeypatch.setenv('AGE_PSI_THRESHOLD', '0.25')
    text = message(alert(), snapshot())
    assert 'Алерт дрифта снят' in text and 'Обнаружен дрифт' not in text
    assert '0.611697' in text and 'Текущий PSI: 0.132446' in text and 'Текущий порог PSI: 0.250000' in text
    assert 'test-00001' in text
    assert 'Текущий замер: недоступен' in message(alert())
    assert 'Текущий замер: недоступен для этого источника' in message({**alert(), 'labels': {'alertname':'DataDrift','job':'other'}}, snapshot())


@pytest.mark.parametrize('name,expected', [('PredictionDrift','Текущий PSI'), ('ModelF1Low','Текущая F1: 0.849000'),
    ('FairnessViolation','Текущее симметричное отношение: 0.951000'), ('ServingMismatch','Текущая доля измененных решений: 0.000000'),
    ('FairnessUnavailable','Оценка предвзятости доступна: да'), ('MonitorUnavailable','получен актуальный расчет')])
def test_recovery_other_rules(name, expected):
    a = alert()
    a['labels']['alertname'] = name
    assert expected in message(a, snapshot())


def test_snapshot_no_proxy_and_stale(monkeypatch):
    state = snapshot()
    def handler(request):
        return httpx.Response(200, json=state if request.url.path == '/status' else {'status':'ok'})
    original = httpx.Client
    def client(**kw):
        assert kw['trust_env'] is False
        return original(transport=httpx.MockTransport(handler), **kw)
    monkeypatch.setattr(notifier.httpx,'Client',client)
    assert notifier.current_snapshot() == state
    state['timestamp'] -= 5000
    assert notifier.current_snapshot() is None


def test_dedup_resolved_preserves_new_incidents_and_active(tmp_path, monkeypatch):
    monkeypatch.setattr(notifier, 'STATE', tmp_path/'events.sqlite3')
    monkeypatch.setattr(notifier, 'current_snapshot', snapshot)
    sent = []
    def notify(payload, **kw):
        sent.extend(payload['alerts'])
        return {'dry_run': False}
    monkeypatch.setattr(notifier,'notify',notify)
    first = alert()
    second = alert('target')
    active = {**second, 'status':'firing'}
    notifier.deliver({'alerts':[first]})
    assert notifier.deliver({'alerts':[first]}) == {'duplicates_skipped':1}
    notifier.deliver({'alerts':[first,second,active]})
    notifier.deliver({'alerts':[active]})
    later = alert(start='2026-11-27T06:10:00Z')
    notifier.deliver({'alerts':[later]})
    assert sent == [first,second,active,active,later]


def test_failed_delivery_can_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(notifier,'STATE',tmp_path/'events.sqlite3')
    monkeypatch.setattr(notifier,'current_snapshot',snapshot)
    def fail(*args, **kwargs):
        raise RuntimeError('test')
    monkeypatch.setattr(notifier,'notify',fail)
    with pytest.raises(RuntimeError):
        notifier.deliver({'alerts':[alert()]})
    monkeypatch.setattr(notifier,'notify',lambda *a,**kw: {'dry_run':False})
    assert notifier.deliver({'alerts':[alert()]}) == {'dry_run':False}
    assert notifier.deliver({'alerts':[alert()]}) == {'duplicates_skipped':1}


def test_dashboard_and_notification_config():
    root = Path(__file__).resolve().parents[1]
    dashboard = json.loads((root/'grafana/dashboards/creditpulse-kontur.json').read_text(encoding='utf-8'))
    assert len(dashboard['panels']) == 6
    panel = dashboard['panels'][1]
    assert panel['type'] == 'table'
    assert len(panel['targets']) == 1
    target = panel['targets'][0]
    assert target['instant'] and not target['range'] and target['format'] == 'table'
    expr = target['expr']
    for metric, indicator in [('ml_input_psi', 'psi'), ('ml_feature_psi_threshold', 'threshold'),
                              ('ml_feature_drift', 'drift')]:
        assert metric in expr and f'"indicator", "{indicator}"' in expr
    assert expr.count('label_replace(') == 3
    assert expr.count('topk(5,') == 1
    assert expr.count(' * 0 - 1') == 2
    matrix, organize = panel['transformations']
    assert matrix['id'] == 'groupingToMatrix'
    assert matrix['options'] == dict(rowField='feature', columnField='indicator', valueField='Value')
    assert organize['options']['renameByName'] == {
        'feature\\indicator': 'Признак', 'psi': 'PSI', 'threshold': 'Порог PSI', 'drift': 'Дрифт'}
    mapping = panel['fieldConfig']['overrides'][0]['properties'][0]['value'][0]['options']
    assert mapping['-1']['text'] == 'Нет данных' and mapping['-1']['color'] == 'gray'
    assert '0.25' not in json.dumps(panel) and '0.1' not in json.dumps(panel)
    cfg = yaml.safe_load((root/'alertmanager/alertmanager.yml').read_text(encoding='utf-8'))
    assert cfg['route']['repeat_interval'] == '1m' and 'feature' in cfg['route']['group_by']
    assert cfg['receivers'][0]['webhook_configs'][0]['send_resolved'] is True
