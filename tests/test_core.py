import numpy as np
import pandas as pd
import pytest
from monitoring.core import normalize, split, fit, simulate, predict, metrics


@pytest.fixture(scope='module')
def data():
    # Синтетическая выборка для тестов без сетевых запросов.
    rng = np.random.default_rng(42)
    n = 1000
    age = rng.integers(18, 75, n)
    income = rng.normal(size=n)
    raw = pd.DataFrame({'age': age, 'income': income, 'purpose': rng.choice(['car','business','education'], n),
                        'personal_status': rng.choice(['male single','female div/dep/mar'],n),
                        'class': np.where(income > -.5, 'good','bad')})
    return normalize(raw)


@pytest.fixture(scope='module')
def fitted(data):
    tr, ref, work = split(data)
    model, features = fit(tr)
    return tr, ref, work, model, features


def test_split(fitted):
    tr, ref, work, model, features = fitted
    assert [len(tr),len(ref),len(work)] == [600,200,200]
    assert not (set(tr.index)&set(ref.index) or set(tr.index)&set(work.index) or set(ref.index)&set(work.index))
    assert {'target','sex','personal_status'}.isdisjoint(features)


def test_drift(fitted):
    _,ref,work,*_ = fitted
    original=work.copy(deep=True)
    drift=simulate(work,'data_drift')
    assert len(drift)==len(work) and drift.target.mean()==.35
    assert set(zip(drift.age-5,drift.income,drift.target)).issubset(set(zip(work.age,work.income,work.target)))
    pd.testing.assert_frame_equal(original,work)


def test_quality(fitted):
    _,ref,work,model,features=fitted
    normal=metrics(predict(model,features,work))
    bad=metrics(predict(model,features,work,'quality_drop'))
    assert normal['f1']-bad['f1']>.1
    assert np.isclose(bad['auc'],1-normal['auc'])
    assert bad['mae']>normal['mae']


def test_fairness(fitted):
    _,ref,work,model,features=fitted
    result=metrics(predict(model,features,work,'fairness'))
    assert result['fairness_valid']==1 and result['di']==0 and result['parity']==0
    assert result['rates']['male']>0


def test_fairness_zero_denominator():
    frame=pd.DataFrame({'target':[1,0]*20,'prediction':[1,0]*20,'score':[.8,.2]*20,'sex':['female','male']*20,'age':[40]*40})
    res=metrics(frame)
    assert np.isnan(res['di']) and res['parity']==0 and res['fairness_valid']==1
    frame['prediction']=0
    assert metrics(frame)['fairness_valid']==0


def test_evidently_integration(fitted,tmp_path):
    pytest.importorskip('evidently')
    from monitoring.drift import evaluate
    from monitoring.service import config
    _,ref,work,model,features=fitted
    base=predict(model,features,ref)
    current=predict(model,features,simulate(work,'data_drift'))
    result=evaluate(base,current,features,tmp_path,'data_drift',config())
    assert result['flags']['target']==1
    assert (tmp_path/'reports/data_drift.html').exists()
    assert (tmp_path/'reports/data_drift.json').exists()
    assert set(features).issubset(result['psi'])
