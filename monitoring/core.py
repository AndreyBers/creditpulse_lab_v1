"""Воспроизводимое разбиение данных, обучение и симуляция инцидентов."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, mean_absolute_error

SEED = 271126
SCENARIOS = ('normal', 'age_shift', 'portfolio_shift', 'data_drift', 'quality_drop', 'fairness', 'combined')
LEVELS = {1: (2, .55, .30, .30), 2: (5, .45, .60, .65), 3: (9, .35, 1., 1.)}
# Сдвиг возраста, доля класса good, доля ошибок выдачи, снижение оценки группы female.
TARGET = 'target'
EXCLUDED = {TARGET, 'sex', 'personal_status'}


def normalize(frame):
    frame = frame.copy()
    if 'class' not in frame or 'personal_status' not in frame:
        raise ValueError('В credit-g отсутствуют столбцы class или personal_status')
    frame['sex'] = frame['personal_status'].astype(str).str.strip(" '\"").str.split().str[0]
    if set(frame['sex']) != {'female', 'male'}:
        raise ValueError('Не удалось определить sex по personal_status')
    frame[TARGET] = frame.pop('class').astype(str).str.strip(" '\"").map({'good': 1, 'bad': 0})
    if frame[TARGET].isna().any():
        raise ValueError('Недопустимые значения class')
    frame[TARGET] = frame[TARGET].astype(np.int64)
    for col in frame.select_dtypes(exclude='number'):
        frame[col] = frame[col].astype(str).str.strip(" '\"")
    return frame.reset_index(drop=True)


def load_credit(directory):
    path = Path(directory) / 'credit-g.csv'
    explicit = os.getenv('CREDIT_CSV', '').strip()
    if explicit:
        return normalize(pd.read_csv(explicit))
    if not path.exists():
        raw = fetch_openml(data_id=31, as_frame=True, data_home=str(Path(directory) / 'openml_cache')).frame
        raw.to_csv(path, index=False)
    return normalize(pd.read_csv(path))


def split(frame):
    strata = frame[TARGET].astype(str) + '_' + frame['sex']
    train, rest = train_test_split(frame, test_size=.4, random_state=SEED, stratify=strata)
    ref, work = train_test_split(rest, test_size=.5, random_state=SEED,
                                stratify=rest[TARGET].astype(str) + '_' + rest['sex'])
    return train, ref, work


def fit(train, verbose=False, thread_count=2):
    features = [c for c in train if c not in EXCLUDED]
    cats = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
    model = CatBoostClassifier(iterations=350, depth=5, learning_rate=.05, random_seed=SEED,
                               verbose=verbose, thread_count=thread_count, allow_writing_files=False)
    model.fit(train[features], train[TARGET], cat_features=cats)
    return model, features


def profile(scenario, level=None):
    if scenario not in SCENARIOS:
        raise ValueError(f'Неизвестный сценарий {scenario}')
    if level is None:
        level = 0 if scenario == 'normal' else 2 if scenario == 'age_shift' else 3
    if scenario == 'normal':
        if level != 0:
            raise ValueError('Для normal требуется уровень 0')
        return dict(level=0, age_shift=0, target_share=None, fault_fraction=0., bias_strength=0.)
    if level not in LEVELS:
        raise ValueError('Уровень инцидента должен быть 1, 2 или 3')
    age, share, fault, bias = LEVELS[level]
    # Сценарий data_drift уровня 3 увеличивает возраст на 5 лет.
    if scenario in ('data_drift', 'combined'):
        age = {1: 2, 2: 3, 3: 5}[level]
    return dict(level=level, age_shift=age if scenario in ('age_shift','data_drift','combined') else 0,
                target_share=share if scenario in ('portfolio_shift','data_drift','combined') else None,
                fault_fraction=fault if scenario in ('quality_drop','combined') else 0.,
                bias_strength=bias if scenario in ('fairness','combined') else 0.)


def simulate(work, scenario, level=None):
    spec = profile(scenario, level)
    out = work.copy(deep=True)
    out['source_row_id'] = out.index
    if spec['target_share'] is not None:
        # Сохраняем исходные метки и состав групп по полу.
        chunks = []
        for sex, cohort in out.groupby('sex', sort=True):
            good_n = round(len(cohort) * spec['target_share'])
            for k, count in ((1, good_n), (0, len(cohort) - good_n)):
                group = cohort[cohort[TARGET].eq(k)]
                if count and group.empty:
                    raise ValueError(f'Нет наблюдений класса {k} в группе {sex}')
                rng = np.random.default_rng(SEED + k + (100 if sex == 'female' else 200))
                order = rng.permutation(len(group))
                # Порядок строк постоянный, меняется только требуемое количество.
                chosen = np.resize(order, count) if count else []
                chunks.append(group.iloc[chosen])
        out = pd.concat(chunks).sample(frac=1, random_state=SEED).copy()
    out['age'] += spec['age_shift']
    return out.reset_index(drop=True)


def predict(model, features, frame, scenario='normal', level=None):
    spec = profile(scenario, level)
    out = frame.copy()
    scores = model.predict_proba(out[features])[:, 1]
    out['shadow_score'] = scores.copy()
    out['shadow_prediction'] = (scores >= .5).astype(int)
    # Вносим сбой выдачи в фиксированное подмножество позиций.
    if spec['fault_fraction']:
        order = np.random.default_rng(SEED + 9).permutation(len(out))
        chosen = order[:round(len(out) * spec['fault_fraction'])]
        scores = scores.copy()
        scores[chosen] = 1 - scores[chosen]
    if spec['bias_strength']:
        scores = np.where(out['sex'].eq('female'), scores * (1-spec['bias_strength']), scores)
    out['score'] = scores
    out['prediction'] = (scores >= .5).astype(int)
    return out


def diagnosis(frame, working_normal, reference_metrics, min_group=20):
    """Сравнение прогнозов на одинаковых строках, без вывода о причинности."""
    delivered = metrics(frame, min_group)
    shadow = metrics(frame.assign(score=frame.shadow_score, prediction=frame.shadow_prediction), min_group)
    source_ids = set(frame.source_row_id)
    original_ids = set(working_normal.source_row_id)
    return dict(shadow_f1=shadow['f1'], shadow_auc=shadow['auc'], shadow_parity=shadow['parity'],
                serving_f1_delta=delivered['f1']-shadow['f1'],
                cohort_f1_delta=shadow['f1']-reference_metrics['f1'],
                serving_flip_rate=float(frame.prediction.ne(frame.shadow_prediction).mean()),
                serving_score_delta=float((frame.score-frame.shadow_score).abs().mean()),
                unique_source_share=len(source_ids)/len(frame),
                cohort_overlap=len(source_ids & original_ids)/len(original_ids),
                approval_gap=delivered['rates']['male']-delivered['rates']['female'])


def metrics(frame, min_group=20):
    y, p, score = frame[TARGET], frame['prediction'], frame['score']
    rates = {g: float(p[frame.sex.eq(g)].mean()) for g in ('female', 'male')}
    counts = {g: int(frame.sex.eq(g).sum()) for g in rates}
    female, male = rates['female'], rates['male']
    valid = min(counts.values()) >= min_group and max(female, male) > 0
    return dict(f1=float(f1_score(y, p, zero_division=0)),
                auc=float(roc_auc_score(y, score)) if y.nunique() == 2 else float('nan'),
                mae=float(mean_absolute_error(y, p)), positive_rate=float(p.mean()),
                target_rate=float(y.mean()), age_mean=float(frame.age.mean()),
                di=female/male if valid and male > 0 else float('nan'),
                parity=min(female, male)/max(female, male) if valid else float('nan'),
                fairness_valid=int(valid), rates=rates, counts=counts, rows=len(frame))
