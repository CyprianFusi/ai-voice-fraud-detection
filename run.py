import json,time
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score,precision_score,recall_score
from detector import dataset,train,LABELS
from joblib import dump

def main():
    rows=dataset(); tr=[r for r in rows if r[2]<4]; te=[r for r in rows if r[2]>=4]; model=train(tr)
    x=[r[0] for r in te]; y=np.array([r[1] for r in te]); t=time.perf_counter(); p=model.predict(x); elapsed=time.perf_counter()-t
    result={'train':len(tr),'test':len(te),'macro_f1':f1_score(y,p,average='macro',zero_division=0),'macro_precision':precision_score(y,p,average='macro',zero_division=0),'macro_recall':recall_score(y,p,average='macro',zero_division=0),'batch_ms':elapsed*1000,'per_label_f1':dict(zip(LABELS,f1_score(y,p,average=None,zero_division=0).tolist()))}
    Path('results').mkdir(exist_ok=True); Path('results/metrics.json').write_text(json.dumps(result,indent=2)); dump(model,'results/model.joblib'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
