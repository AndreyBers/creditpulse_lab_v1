import numpy as np
import pandas as pd
import pytest
from monitoring.core import normalize, split, fit, simulate, predict, metrics, diagnosis, profile

@pytest.fixture(scope='module')
def lab():
    rng=np.random.default_rng(20261127)
    x=rng.normal(size=1000)
    frame=normalize(pd.DataFrame({'age':rng.integers(18,75,1000), 'signal':x,
        'personal_status':rng.choice(['male single','female div/dep/mar'],1000),
        'class':np.where(x>-.5,'good','bad')}))
    tr, ref, work=split(frame)
    model, features=fit(tr)
    return ref,work,model,features


def test_age_only(lab):
    _,w,*_=lab
    base=simulate(w,'normal')
    for level,years in [(1,2),(2,5),(3,9)]:
        new=simulate(w,'age_shift',level)
        assert (new.age-base.age).eq(years).all()
        pd.testing.assert_frame_equal(new.drop(columns='age'),base.drop(columns='age'))
    assert profile('data_drift')['age_shift']==5


def test_portfolio_replay(lab):
    _,w,*_=lab
    normal=simulate(w,'normal')
    for level,expected in [(1,.55),(2,.45),(3,.35)]:
        cur=simulate(w,'portfolio_shift',level)
        pd.testing.assert_frame_equal(cur,simulate(w,'portfolio_shift',level))
        assert abs(cur.target.mean()-expected)<=.01
        assert cur.sex.value_counts().to_dict()==normal.sex.value_counts().to_dict()
        original=w.loc[cur.source_row_id].reset_index(drop=True)
        pd.testing.assert_frame_equal(cur.drop(columns='source_row_id'),original)
    assert len(set(cur.source_row_id))<=len(w)


def test_shadow_fault_and_recovery(lab):
    ref,w,m,features=lab
    base=simulate(w,'normal')
    normal=predict(m,features,base)
    r=metrics(predict(m,features,ref))
    flips=[]
    for level in (1,2,3):
        cur=predict(m,features,base,'quality_drop',level)
        np.testing.assert_array_equal(cur.shadow_score,normal.score)
        d=diagnosis(cur,normal,r)
        assert d['shadow_f1']==metrics(normal)['f1']
        assert abs(d['cohort_f1_delta']+d['serving_f1_delta']-(metrics(cur)['f1']-r['f1']))<1e-12
        flips.append(d['serving_flip_rate'])
    assert flips==sorted(flips) and flips[-1]>.95
    pd.testing.assert_frame_equal(normal,predict(m,features,simulate(w,'normal')))


def test_bias_only_changes_female(lab):
    _,w,m,features=lab
    base=simulate(w,'normal')
    normal=predict(m,features,base)
    for level in (1,2,3):
        cur=predict(m,features,base,'fairness',level)
        np.testing.assert_array_equal(cur.loc[cur.sex.eq('male'),'score'],normal.loc[normal.sex.eq('male'),'score'])
        np.testing.assert_allclose(cur.score,normal.score*np.where(cur.sex.eq('female'),1-profile('fairness',level)['bias_strength'],1))
    assert metrics(cur)['parity']==0

@pytest.mark.parametrize('scenario,level',[('normal',1),('age_shift',0),('fairness',4),('wrong',1)])
def test_invalid(scenario,level):
    with pytest.raises(ValueError): profile(scenario,level)


def test_batch_evidence(lab,tmp_path,monkeypatch):
    from monitoring import service
    ref,w,m,features=lab
    monitor=service.Monitor()
    monitor.work=w; monitor.model=m; monitor.features=features
    monitor.reference=predict(m,features,ref.assign(source_row_id=ref.index))
    monitor.working_normal=predict(m,features,simulate(w,'normal'))
    monitor.ref_metrics=metrics(monitor.reference)
    monitor.reference_hash='test-hash'
    monkeypatch.setattr(service,'ART',tmp_path)
    # Подменяем только ввод и вывод Evidently. Расчеты и сохранение результатов выполняются.
    def fake(reference,current,features,folder,scenario,cfg):
        p=folder/'reports';p.mkdir();(p/f'{scenario}.html').write_text('stub');(p/f'{scenario}.json').write_text('{}')
        return {'psi':{'age':0.},'flags':{'age':0},'feature_share':0.,'dataset_drift':0}
    monkeypatch.setattr(service,'evaluate',fake)
    a=monitor.run('normal'); b=monitor.run('age_shift',2); c=monitor.run()
    assert a['batch_id']!=b['batch_id']!=c['batch_id']
    assert b['profile']==c['profile'] and b['reference_sha256']==a['reference_sha256']
    for d in (a,b,c):
        folder=tmp_path/'batches'/d['batch_id']
        assert (folder/'decisions.csv').exists() and (folder/'summary.json').exists()
    assert len((tmp_path/'history.jsonl').read_text().splitlines())==3
