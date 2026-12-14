import numpy as np
from scipy.signal import resample_poly, butter, sosfilt
from math import gcd

def prepare(samples,sr,telephone=False,noise=0.,seed=42):
    x=np.asarray(samples,dtype=np.float32)
    if x.ndim==2: x=x.mean(axis=1)
    if x.ndim!=1 or not len(x) or sr<=0 or not np.isfinite(x).all(): raise ValueError('Invalid audio')
    g=gcd(sr,16000); x=resample_poly(x,16000//g,sr//g)
    if telephone: x=sosfilt(butter(4,[300,3400],fs=16000,btype='bandpass',output='sos'),x)
    if noise: x=x+np.random.default_rng(seed).normal(0,noise,len(x))
    return np.clip(x,-1,1).astype(np.float32)

def windows(x,seconds=8,hop=4):
    n,h=int(seconds*16000),int(hop*16000)
    if not 0<h<=n: raise ValueError('Invalid window/hop')
    for start in range(0,len(x),h):
        end=min(start+n,len(x)); yield start/16000,end/16000,x[start:end]
        if end==len(x): break

class Transcriber:
    def __init__(self,model='base',device='cpu',compute_type='int8',offline=True):
        from faster_whisper import WhisperModel
        self.model=WhisperModel(model,device=device,compute_type=compute_type,local_files_only=offline)
    def __call__(self,x):
        segments,_=self.model.transcribe(x,language='de',beam_size=1,condition_on_previous_text=False,vad_filter=True)
        return ' '.join(s.text.strip() for s in segments)
