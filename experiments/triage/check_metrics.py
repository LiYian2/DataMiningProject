"""Small analytic checks for time support, denominators and alarm merging."""
import numpy as np
import json
from triage_core import trailing_mean, event_metrics, burden, error2

x=np.arange(240,dtype=float).reshape(80,3)
rolling=trailing_mean(x)
for t in (0,1,62,63,64,79):
    np.testing.assert_allclose(rolling[t],x[max(0,t-63):t+1].mean(0),rtol=0,atol=0)
# A future contribution cannot change the recommendation at an earlier alarm.
energy=np.zeros((100,15));energy[:51,2]=3;energy[51:,9]=1000
alarm=np.zeros(100,dtype=bool);alarm[50]=True
row=event_metrics(alarm,energy,40,80,[2])
assert row['joint_first1'] and not row['oracle_joint1']
assert row['joint_coverage1']==1/40 and row['first_alarm_index']==50
assert not event_metrics(np.zeros(100,dtype=bool),energy,40,80,[2])['joint_first1']
# <=60 intervening zeros merge; 61 zeros start a new episode.
a=np.zeros(130,dtype=bool);a[[0,61,123]]=True
b=burden(a);assert b['alarm_episodes']==3 and b['merged_episodes']==2
normal=np.ones(130,dtype=bool);normal[30]=False
assert burden(a,normal)['merged_episodes']==3
# CATCH's time energy promotes residuals to float64 before squaring.
e=np.full((1,2,15),.1,dtype=np.float32)
assert np.array_equal(error2(e),np.square(e.astype(np.float64).reshape(-1,15)))
assert json.loads(json.dumps({'passed':bool(np.mean([1.])>=np.mean([0.]))}))['passed']
print('Analytic time-support, missed-event, merging and arithmetic checks passed.')
