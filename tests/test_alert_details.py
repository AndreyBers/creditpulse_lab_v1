import json
from pathlib import Path
from types import SimpleNamespace

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.parser import text_string_to_metric_families
from monitoring.service import Collector, Monitor, config
from monitoring.telegram import message, notify


def test_individual_psi_thresholds(monkeypatch):
    for key, value in {'PSI_THRESHOLD': '0.41', 'AGE_PSI_THRESHOLD': '0.26',
                       'TARGET_PSI_THRESHOLD': '0.11', 'PREDICTION_PSI_THRESHOLD': '0.12'}.items():
        monkeypatch.setenv(key, value)
    monitor = Monitor()
    current = dict(f1=.7, auc=.8, mae=.2, positive_rate=.6, target_rate=.7,
                   age_mean=40, di=.9, parity=.9, fairness_valid=1, rows=200,
                   rates={'female': .5, 'male': .6}, counts={'female': 50, 'male': 150})
    psi = {'age': .611697, 'duration': .34, 'sex': .01, 'target': .513, 'prediction': .14}
    monitor.snapshot = dict(scenario='normal', timestamp=123, config=config(), current=current,
                            reference=current, features=['age', 'duration'], f1_threshold=.6,
                            drift=dict(psi=psi, flags=dict.fromkeys(psi, 0), feature_share=0, dataset_drift=0))
    registry = CollectorRegistry()
    registry.register(Collector(monitor))
    families = list(text_string_to_metric_families(generate_latest(registry).decode()))
    actual = {s.labels['feature']: s.value for f in families for s in f.samples
              if s.name == 'ml_feature_psi_threshold'}
    assert actual == {'age': .26, 'duration': .41, 'sex': .41, 'target': .11, 'prediction': .12}
    actual_psi = {s.labels['feature']: s.value for f in families for s in f.samples
                  if s.name == 'ml_feature_psi'}
    assert actual_psi == psi


def test_telegram_numeric_details(monkeypatch):
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', '123:abc')
    monkeypatch.setenv('TELEGRAM_CHAT_ID', '456')
    monkeypatch.setenv('LOCAL_PROXY', '')
    alert = {'status': 'firing', 'labels': {'alertname': 'DataDrift', 'feature': 'age'},
             'annotations': {'summary': 'Обнаружен дрифт', 'description': 'Столбец: age\nМетод: PSI\nЗначение PSI: 0.611697\nПорог PSI: 0.250000'}}
    def run(args, **kwargs):
        config_line = next(s for s in kwargs['input'].decode().splitlines() if s.startswith('data-binary = '))
        body = json.loads(json.loads(config_line.split(' = ', 1)[1]))
        assert body['text'] == message(alert)
        assert '0.611697' in body['text'] and '0.250000' in body['text']
        return SimpleNamespace(returncode=0, stdout=b'{"ok":true}')
    assert notify({'alerts': [alert]}, run) == {'dry_run': False}
    assert 'не текущий замер' not in message(alert)
    alert['status'] = 'resolved'
    assert 'не текущий замер' in message(alert)
    assert '0.611697' in message(alert)


def test_alert_rules_have_numeric_annotations():
    import yaml
    rules = yaml.safe_load((Path(__file__).resolve().parents[1] / 'prometheus/alerts.yml').read_text(encoding='utf-8'))['groups'][0]['rules']
    by_name = {r['alert']: r for r in rules}
    assert len(by_name) == 7
    for name in ('DataDrift', 'PredictionDrift'):
        text = by_name[name]['annotations']['description']
        assert 'ml_feature_psi{' in text and 'ml_feature_psi_threshold{' in text
        assert '$labels.feature' in text and '$labels.job' in text and '$labels.instance' in text
        assert 'недоступно' in text


def test_grouped_notifications_not_truncated(monkeypatch):
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', '123:abc')
    monkeypatch.setenv('TELEGRAM_CHAT_ID', '456')
    monkeypatch.setenv('LOCAL_PROXY', '')
    alerts = [{'status': 'firing', 'labels': {'alertname': 'DataDrift'},
               'annotations': {'summary': f'Столбец {i:02d}', 'description': 'Значение PSI: 0.611697\nПорог PSI: 0.250000\n' + 'Описание ' * 35}}
              for i in range(22)]
    sent = []
    def run(args, **kwargs):
        line = next(s for s in kwargs['input'].decode().splitlines() if s.startswith('data-binary = '))
        sent.append(json.loads(json.loads(line.split(' = ', 1)[1]))['text'])
        return SimpleNamespace(returncode=0, stdout=b'{"ok":true}')
    notify({'alerts': alerts}, run)
    assert len(sent) > 1
    assert all(len(part) <= 4000 for part in sent)
    assert '\n\n'.join(sent) == '\n\n'.join(message(a) for a in alerts)
