import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from monitoring import core, model_store, service


@pytest.fixture(scope='module')
def dataset():
    rng = np.random.default_rng(42)
    n = 400
    signal = rng.normal(size=n)
    return core.normalize(pd.DataFrame(dict(age=rng.integers(18, 75, n), signal=signal,
        purpose=rng.choice(['car', 'education'], n), personal_status=rng.choice(['male single', 'female div/dep/mar'], n),
        **{'class': np.where(signal > -.5, 'good', 'bad')})))


@pytest.mark.parametrize('legacy_dtype', ['int32', 'int64'])
def test_legacy_model_load_without_retraining(tmp_path, monkeypatch, dataset, legacy_dtype):
    # Проверяем оба варианта целевого типа, включая прежний Windows int32.
    train, ref, work = core.split(dataset.astype({core.TARGET: legacy_dtype}))
    model, features = core.fit(train)
    model.save_model(str(tmp_path/'catboost.cbm'))
    for name, df in [('train', train), ('reference', ref), ('working', work)]:
        df.to_csv(tmp_path/f'{name}.csv', index=True, index_label='source_row_id')
    reference = core.predict(model, features, ref.assign(source_row_id=ref.index))
    reference.to_csv(tmp_path/'reference_predictions.csv', index=False)
    # Формат сохранения метаданных предыдущей версии.
    legacy_hash = hashlib.sha256(reference.to_csv(index=False).encode()).hexdigest()
    (tmp_path/'metadata.json').write_text(json.dumps(dict(seed=core.SEED, features=features,
        sizes=[len(train),len(ref),len(work)], reference_sha256=legacy_hash)), encoding='utf-8')
    hashes = {name:model_store.digest(tmp_path/name) for name in model_store.FILES}
    monkeypatch.setattr(service, 'ART', tmp_path)
    monkeypatch.setattr(model_store, 'fit', lambda *a, **k: pytest.fail('Переобучение при запуске'))
    monkeypatch.setattr(model_store, 'load_credit', lambda *a: pytest.fail('Загрузка OpenML при запуске'))
    monkeypatch.setattr(service.Monitor, 'run', lambda self, scenario: None)
    m = service.Monitor()
    m.initialize()
    assert m.reference_hash == legacy_hash
    assert m.features == features
    pd.testing.assert_frame_equal(m.work, work.astype({core.TARGET: 'int64'}))
    assert m.reference[core.TARGET].dtype == np.dtype('int64')
    np.testing.assert_allclose(m.working_normal.score, core.predict(model, features, core.simulate(work, 'normal')).score)
    assert hashes == {name:model_store.digest(tmp_path/name) for name in model_store.FILES}


def test_explicit_training_and_integrity(tmp_path, monkeypatch, dataset):
    monkeypatch.setattr(model_store, 'load_credit', lambda _: dataset)
    # Тест использует те же параметры модели, но ограничивает число потоков.
    monkeypatch.setattr(model_store, 'fit', lambda train, **kw: core.fit(train))
    (tmp_path/'history.jsonl').write_text('old history', encoding='utf-8')
    metadata = model_store.train_bundle(tmp_path, service.config())
    assert set(metadata['hashes']) == set(model_store.FILES[:-1])
    loaded = model_store.load_bundle(tmp_path)
    assert loaded[-1] == metadata
    assert loaded[2][core.TARGET].dtype == loaded[3][core.TARGET].dtype == np.dtype('int64')
    with pytest.raises(ValueError, match='--force'):
        model_store.train_bundle(tmp_path, service.config())
    model_store.train_bundle(tmp_path, service.config(), force=True)
    assert (tmp_path/'history.jsonl').read_text() == 'old history'
    with (tmp_path/'working.csv').open('a') as f:
        f.write('corruption')
    with pytest.raises(ValueError, match='целостность'):
        model_store.load_bundle(tmp_path)


def test_missing_model_has_clear_error(tmp_path):
    with pytest.raises(ValueError, match='scripts.train_model'):
        model_store.load_bundle(tmp_path)
