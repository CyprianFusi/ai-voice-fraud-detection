import numpy as np
from detector import dataset,train,assess
from audio import prepare,windows

def test_split():
    rows=dataset(); assert len(rows)==36; assert len({r[0] for r in rows})==36

def test_prediction():
    m=train(dataset()); r=assess(m,'Zeitdruck'); assert len(r['scores'])==5; assert all(0<=v<=1 for v in r['scores'].values()); assert assess(m,'')['status']=='insufficient_input'

def test_audio():
    x=prepare(np.zeros(8000),8000,True); assert len(x)==16000; assert np.isfinite(x).all()

def test_windows():
    w=list(windows(np.zeros(16000*10))); assert [(a,b) for a,b,_ in w]==[(0,8),(4,10)]
