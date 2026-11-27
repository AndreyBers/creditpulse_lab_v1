"""Расчет дрифта через API Evidently 0.6.7 и передача результатов в Prometheus."""
import json
from pathlib import Path
import pandas as pd


def psi_thresholds(cfg):
    """Индивидуальные пороги PSI, общие для Evidently и Prometheus."""
    return {'age': cfg['age_psi'], 'target': cfg['target_psi'], 'prediction': cfg['prediction_psi']}


def evaluate(reference, current, features, directory, scenario, cfg):
    from evidently import ColumnMapping
    from evidently.report import Report
    from evidently.metrics import DatasetDriftMetric, DataDriftTable
    # Метки и прогнозы рассматриваем как категориальные признаки.
    cols = list(features) + ['sex', 'target', 'prediction']
    ref, cur = reference[cols].copy(), current[cols].copy()
    for col in ('target', 'prediction'):
        ref[col], cur[col] = ref[col].astype(str), cur[col].astype(str)
    nums = [c for c in cols if pd.api.types.is_numeric_dtype(ref[c])]
    cats = [c for c in cols if c not in nums]
    mapping = ColumnMapping(target=None, prediction=None, numerical_features=nums, categorical_features=cats)
    thresholds = psi_thresholds(cfg)
    common = dict(stattest='psi', stattest_threshold=cfg['psi'], per_column_stattest_threshold=thresholds)
    report = Report(metrics=[DatasetDriftMetric(columns=features, drift_share=cfg['drift_share'], **common),
                             DataDriftTable(columns=cols, **common)])
    report.run(reference_data=ref, current_data=cur, column_mapping=mapping)
    raw = report.as_dict()
    results = [m['result'] for m in raw['metrics']]
    summary = next(m for m in results if 'drift_share' in m)
    table = next(m['drift_by_columns'] for m in results if 'drift_by_columns' in m)
    values = {c: float(table[c]['drift_score']) for c in cols}
    flags = {c: int(table[c]['drift_detected']) for c in cols}
    folder = Path(directory) / 'reports'
    folder.mkdir(parents=True, exist_ok=True)
    report.save_html(str(folder / f'{scenario}.html'))
    (folder / f'{scenario}.json').write_text(json.dumps(raw, ensure_ascii=False, default=str), encoding='utf-8')
    return dict(psi=values, flags=flags, feature_share=float(summary['share_of_drifted_columns']),
                dataset_drift=int(summary['dataset_drift']))
