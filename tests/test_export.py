from prometheus_client import CollectorRegistry, generate_latest
from monitoring.service import Collector, Monitor, config


def test_metrics():
    m=Monitor()
    m.snapshot={'scenario':'normal','timestamp':123,'config':config(),'current':dict(f1=.7,auc=.8,mae=.2,positive_rate=.6,target_rate=.7,age_mean=40,di=.9,parity=.9,fairness_valid=1,rows=200,rates={'female':.5,'male':.6},counts={'female':50,'male':150}), 'features':['age'],'f1_threshold':.6,'drift':{'psi':{'age':.12,'target':.3},'flags':{'age':1,'target':1},'feature_share':1.,'dataset_drift':1}}
    m.snapshot['reference']=m.snapshot['current']
    reg=CollectorRegistry(); reg.register(Collector(m))
    s=generate_latest(reg).decode()
    assert 'ml_f1 0.7' in s and 'ml_input_psi{feature="age"} 0.12' in s
    assert 'ml_input_psi{feature="target"}' not in s
    assert 'ml_feature_drift{feature="target"} 1.0' in s
    m.error='error'
    assert 'ml_monitor_ok 0.0' in generate_latest(reg).decode()
