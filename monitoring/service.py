import asyncio
from contextlib import asynccontextmanager
import json
import uuid
import logging
import math
import os
from pathlib import Path
import threading
import time
from fastapi import FastAPI, HTTPException, Response, Query
from fastapi.staticfiles import StaticFiles
from prometheus_client import CollectorRegistry, generate_latest, CONTENT_TYPE_LATEST
from prometheus_client.core import GaugeMetricFamily
from .core import simulate, predict, metrics, SCENARIOS, profile, diagnosis
from .drift import evaluate, psi_thresholds

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)
ART = Path(os.getenv('ARTIFACTS_DIR', 'artifacts'))


def config():
    settings = {'f1_drop': ('F1_DROP', .10), 'psi': ('PSI_THRESHOLD', .40),
                'age_psi': ('AGE_PSI_THRESHOLD', .25), 'target_psi': ('TARGET_PSI_THRESHOLD', .10),
                'prediction_psi': ('PREDICTION_PSI_THRESHOLD', .10), 'drift_share': ('DRIFT_SHARE', .20),
                'fairness_min': ('FAIRNESS_MIN_RATIO', .80), 'min_group': ('MIN_GROUP_SIZE', 20),
                'interval': ('BATCH_INTERVAL_SECONDS', 60)}
    result = {k: type(default)(os.getenv(env, str(default))) for k, (env, default) in settings.items()}
    if not all(0 < result[k] <= 1 for k in ('f1_drop','drift_share','fairness_min')) or not all(result[k] > 0 for k in ('psi','age_psi','target_psi','prediction_psi','min_group','interval')):
        raise ValueError('Недопустимые пороги мониторинга')
    return result


def safe_json(value):
    if isinstance(value, dict): return {k: safe_json(v) for k,v in value.items()}
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


class Monitor:
    def __init__(self):
        self.cfg = config()
        self.snapshot = None
        self.error = None
        self.lock = threading.Lock()
        self.scenario = 'normal'
        self.level = 0
        self.session = uuid.uuid4().hex[:12]
        self.batch = 0

    def initialize(self):
        ART.mkdir(parents=True, exist_ok=True)
        from .model_store import load_bundle
        log.info('Загрузка сохраненной модели и выборок')
        self.model, self.features, self.work, self.reference, metadata = load_bundle(ART)
        self.working_normal = predict(self.model, self.features, simulate(self.work, 'normal'))
        self.reference_hash = metadata['reference_sha256']
        self.ref_metrics = metrics(self.reference, self.cfg['min_group'])
        log.info('Модель загружена; эталонная F1=%.6f', self.ref_metrics['f1'])
        self.run('normal')

    def run(self, scenario=None, level=None):
        with self.lock:
            if scenario is not None:
                spec = profile(scenario, level)
                self.scenario, self.level = scenario, spec['level']
            scenario = self.scenario
            spec = profile(scenario, self.level)
            try:
                current = predict(self.model, self.features, simulate(self.work, scenario, self.level), scenario, self.level)
                self.batch += 1
                batch_id = f'{self.session}-{self.batch:05d}'
                folder = ART / 'batches' / batch_id
                folder.mkdir(parents=True, exist_ok=False)
                vals = metrics(current, self.cfg['min_group'])
                drift = evaluate(self.reference, current, self.features, folder, scenario, self.cfg)
                result = dict(scenario=scenario, timestamp=time.time(), batch_id=batch_id, profile=spec,
                              reference_sha256=self.reference_hash,
                              diagnosis=diagnosis(current, self.working_normal, self.ref_metrics, self.cfg['min_group']),
                              report=f'/reports/{scenario}.html',
                              evidence=f'/evidence/{batch_id}/summary.json', current=vals,
                              reference=self.ref_metrics, drift=drift, config=self.cfg,
                              features=self.features, f1_threshold=max(0, self.ref_metrics['f1']-self.cfg['f1_drop']))
                current.to_csv(folder / 'decisions.csv', index=False)
                current.to_csv(ART / f'current_{scenario}.csv', index=False)
                # Последние отчеты доступны в браузере, копии каждого расчета сохраняются.
                import shutil
                (ART / 'reports').mkdir(exist_ok=True)
                for ext in ('html', 'json'):
                    shutil.copyfile(folder / 'reports' / f'{scenario}.{ext}', ART / 'reports' / f'{scenario}.{ext}')
                encoded = json.dumps(safe_json(result), ensure_ascii=False, allow_nan=False)
                (folder / 'summary.json').write_text(encoded, encoding='utf-8')
                temp = ART / 'latest.tmp'
                temp.write_text(encoded, encoding='utf-8')
                temp.replace(ART / 'latest.json')
                with (ART / 'history.jsonl').open('a', encoding='utf-8') as f: f.write(encoded+'\n')
                self.snapshot = result
                self.error = None
                log.info('Сценарий=%s F1=%.3f DI=%s PSI возраста=%.3f', scenario, vals['f1'], vals['di'], drift['psi']['age'])
                return result
            except Exception as exc:
                self.error = type(exc).__name__
                log.exception('Ошибка расчета метрик')
                raise


class Collector:
    def __init__(self, monitor): self.monitor = monitor
    def collect(self):
        m = self.monitor
        def gauge(name, val): return GaugeMetricFamily('ml_'+name, name, value=val)
        yield gauge('monitor_ok', int(m.error is None and m.snapshot is not None))
        s = m.snapshot
        if not s: return
        yield gauge('last_success_timestamp', s['timestamp'])
        yield gauge('stale_after_seconds', max(180, 3*s['config']['interval']))
        for key in ('f1','auc','mae','positive_rate','target_rate','age_mean','di','parity','fairness_valid','rows'):
            yield gauge(key, s['current'][key])
            if key != 'rows': yield gauge('reference_'+key, s['reference'][key])
        yield gauge('f1_threshold', s['f1_threshold'])
        if 'profile' in s:
            yield gauge('incident_level', s['profile']['level'])
            yield gauge('simulated_age_shift', s['profile']['age_shift'])
        for k, v in s.get('diagnosis', {}).items():
            yield gauge(k, v)
        yield gauge('fairness_threshold', s['config']['fairness_min'])
        yield gauge('psi_threshold', s['config']['psi'])
        yield gauge('feature_drift_share', s['drift']['feature_share'])
        yield gauge('dataset_drift', s['drift']['dataset_drift'])
        for name, vals, label in [('feature_psi', s['drift']['psi'], 'feature'), ('feature_drift', s['drift']['flags'], 'feature'),
                                   ('group_positive_rate', s['current']['rates'], 'sex'), ('group_count', s['current']['counts'], 'sex')]:
            family = GaugeMetricFamily('ml_'+name, name, labels=[label])
            for k,v in vals.items(): family.add_metric([k], v)
            yield family
        thresholds = psi_thresholds(s['config'])
        family = GaugeMetricFamily('ml_feature_psi_threshold', 'Порог PSI для каждого столбца', labels=['feature'])
        for k in s['drift']['psi']:
            family.add_metric([k], thresholds.get(k, s['config']['psi']))
        yield family
        family = GaugeMetricFamily('ml_input_psi', 'PSI входных признаков модели', labels=['feature'])
        for k in s['features']: family.add_metric([k], s['drift']['psi'][k])
        yield family
        family = GaugeMetricFamily('ml_scenario', 'Текущий сценарий', labels=['scenario'])
        for name in SCENARIOS: family.add_metric([name], int(name == s['scenario']))
        yield family


monitor = Monitor()
registry = CollectorRegistry(auto_describe=False)
registry.register(Collector(monitor))


async def loop():
    while True:
        await asyncio.sleep(monitor.cfg['interval'])
        try: await asyncio.to_thread(monitor.run)
        except Exception: pass  # Ошибка записана в журнал и отражена в ml_monitor_ok


@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(monitor.initialize)
    task = asyncio.create_task(loop())
    try: yield
    finally:
        task.cancel()
        try: await task
        except asyncio.CancelledError: pass


app = FastAPI(title='CreditPulse / Контур: мониторинг кредитного скоринга', lifespan=lifespan)
app.mount('/reports', StaticFiles(directory=str(ART / 'reports'), check_dir=False), name='reports')
app.mount('/evidence', StaticFiles(directory=str(ART / 'batches'), check_dir=False), name='evidence')


@app.get('/health')
def health():
    if monitor.error or monitor.snapshot is None: raise HTTPException(503, monitor.error or 'Мониторинг не готов')
    return {'status': 'ok', 'scenario': monitor.snapshot['scenario']}


@app.get('/status')
def status():
    return safe_json(monitor.snapshot)


@app.get('/metrics')
def prometheus_metrics():
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


@app.post('/scenario/{scenario}')
def change(scenario: str, level: int | None = Query(None, ge=0, le=3)):
    try: profile(scenario, level)
    except ValueError as exc: raise HTTPException(400, str(exc))
    try: return safe_json(monitor.run(scenario, level))
    except Exception: raise HTTPException(500, 'Ошибка расчета; проверьте журнал')

