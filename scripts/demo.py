"""Последовательное выполнение сценариев и сохранение измеренных метрик."""
import argparse
import csv
import json
from pathlib import Path
import time
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[1]

SHORT = [('normal',0),('data_drift',3),('normal',0),('quality_drop',3),('normal',0),('fairness',3),('normal',0)]
FULL = [('normal',0)]
for incident in ('age_shift','portfolio_shift','quality_drop','fairness'):
    FULL.extend([(incident,1),(incident,2),(incident,3),('normal',0)])
FULL.extend([('data_drift',3),('normal',0),('combined',3),('normal',0)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--hold', type=int, default=65)
    p.add_argument('--full', action='store_true')
    p.add_argument('--output', default=str(ROOT / 'artifacts' / 'replay_summary.csv'))
    a = p.parse_args()
    if a.hold < 45: p.error('Для проверки алертов требуется интервал не менее 45 секунд')
    opener = build_opener(ProxyHandler({}))
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8-sig', newline='') as f:
        writer = None
        for index,(scenario,level) in enumerate(FULL if a.full else SHORT,1):
            with opener.open(Request(f'http://127.0.0.1:8000/scenario/{scenario}?level={level}', method='POST'), timeout=180) as r:
                d = json.load(r)
            c, diag = d['current'], d['diagnosis']
            row = dict(step=index, batch=d['batch_id'], scenario=scenario, level=level,
                       age_shift=d['profile']['age_shift'], target_rate=c['target_rate'],
                       f1=c['f1'], reference_f1=d['reference']['f1'], shadow_f1=diag['shadow_f1'],
                       auc=c['auc'], mae=c['mae'], di=c['di'], parity=c['parity'],
                       female_rate=c['rates']['female'], male_rate=c['rates']['male'],
                       psi_age=d['drift']['psi']['age'], psi_target=d['drift']['psi']['target'],
                       psi_prediction=d['drift']['psi']['prediction'],
                       flip_rate=diag['serving_flip_rate'], cohort_overlap=diag['cohort_overlap'],
                       evidence=d['evidence'])
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys()); writer.writeheader()
            writer.writerow(row); f.flush()
            print(f"#{index} {scenario}/{level}: F1={c['f1']:.3f}; shadow={diag['shadow_f1']:.3f}; DI={c['di']}; PSI возраста={row['psi_age']:.3f}", flush=True)
            time.sleep(a.hold)


if __name__ == '__main__': main()
