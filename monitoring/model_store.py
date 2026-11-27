"""Хранение обученной модели и неизменяемых выборок."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from catboost import CatBoostClassifier
from .core import load_credit, split, fit, predict, metrics, EXCLUDED, SEED, TARGET

FILES = ('catboost.cbm', 'train.csv', 'reference.csv', 'working.csv',
         'reference_predictions.csv', 'metadata.json')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_frame(path):
    frame = pd.read_csv(path, index_col='source_row_id', dtype={TARGET: 'int64'}, float_precision='round_trip')
    frame.index.name = None
    return frame


def train_bundle(directory, cfg, force=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not force and any((directory / name).exists() for name in FILES):
        raise ValueError('Файлы модели уже существуют. Для переобучения используйте --force.')
    print('Загрузка датасета и разделение выборок', flush=True)
    train, ref, work = split(load_credit(directory))
    print(f'Размеры выборок: {len(train)}, {len(ref)}, {len(work)}', flush=True)
    model, features = fit(train, verbose=25, thread_count=-1)
    reference = predict(model, features, ref.assign(source_row_id=ref.index))
    from .service import safe_json
    # Сначала формируем полный комплект во временном каталоге на том же диске.
    with TemporaryDirectory(prefix='training-', dir=directory) as tmp:
        stage = Path(tmp)
        model.save_model(str(stage / 'catboost.cbm'))
        for name, frame in [('train', train), ('reference', ref), ('working', work)]:
            frame.to_csv(stage / f'{name}.csv', index=True, index_label='source_row_id')
        reference.to_csv(stage / 'reference_predictions.csv', index=False)
        metadata = dict(experiment='CreditPulse / Контур', seed=SEED, features=features,
                        sizes=[len(train), len(ref), len(work)],
                        reference_sha256=digest(stage / 'reference_predictions.csv'),
                        reference=safe_json(metrics(reference, cfg['min_group'])), config=cfg,
                        hashes={name: digest(stage / name) for name in FILES[:-1]})
        (stage / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        load_bundle(stage)
        # Метаданные публикуются последними; несовпадение хешей при сбое блокирует запуск.
        for name in FILES:
            (stage / name).replace(directory / name)
    print('Модель и выборки сохранены. Эталонная F1: %.6f' % metadata['reference']['f1'], flush=True)
    return metadata


def load_bundle(directory):
    directory = Path(directory)
    missing = [name for name in FILES if not (directory / name).is_file()]
    if missing:
        raise ValueError('Не найден полный комплект модели: ' + ', '.join(missing) + '. Выполните python -m scripts.train_model по README.')
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    for name in FILES[:-1]:
        expected = metadata.get('hashes', {}).get(name)
        if 'hashes' in metadata and (not expected or digest(directory / name) != expected):
            raise ValueError(f'Нарушена целостность файла {name}')
    if digest(directory / 'reference_predictions.csv') != metadata['reference_sha256']:
        raise ValueError('Хеш эталонных прогнозов не совпадает с метаданными')
    train, ref, work = (read_frame(directory / f'{name}.csv') for name in ('train', 'reference', 'working'))
    groups = [set(df.index) for df in (train, ref, work)]
    if (metadata['sizes'] != [len(train), len(ref), len(work)] or
            any(not df.index.is_unique for df in (train, ref, work)) or
            groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]):
        raise ValueError('Нарушено исходное разбиение выборок')
    features = metadata['features']
    if features != [c for c in train if c not in EXCLUDED] or any(list(df.columns) != list(train.columns) for df in (ref, work)):
        raise ValueError('Нарушен состав признаков модели')
    model = CatBoostClassifier()
    model.load_model(str(directory / 'catboost.cbm'))
    if list(model.feature_names_) != features:
        raise ValueError('Признаки модели не соответствуют метаданным')
    reference = pd.read_csv(directory / 'reference_predictions.csv', dtype={TARGET: 'int64'}, float_precision='round_trip')
    if list(reference.source_row_id) != list(ref.index):
        raise ValueError('Эталонные прогнозы не соответствуют эталонной выборке')
    # Старый комплект v3.6 не имеет хешей всех файлов. Сверяем прогнозы с моделью.
    actual = predict(model, features, ref.assign(source_row_id=ref.index))
    import numpy as np
    if not np.allclose(reference.score, actual.score, rtol=0, atol=1e-12) or not np.array_equal(reference.prediction, actual.prediction):
        raise ValueError('Сохраненная модель не соответствует эталонным прогнозам')
    # Проверяем исходные значения, а не только ID и прогнозы.
    pd.testing.assert_frame_equal(reference[ref.columns].reset_index(drop=True), ref.reset_index(drop=True), check_dtype=False)
    return model, features, work, reference, metadata
