import io,time
import streamlit as st
import soundfile as sf
from detector import train,dataset,assess
from audio import prepare,windows,Transcriber
st.title('Voice Fraud Research Demonstrator')
st.warning('Experimental indicators only. No finding of fraud or assurance of safety. Use only consented audio.')
@st.cache_resource
def classifier(): return train([r for r in dataset() if r[2]<4])
@st.cache_resource
def asr(): return Transcriber()
model=classifier(); threshold=st.slider('Review threshold',0.1,0.9,0.5)
text=st.text_area('German text / abstract risk annotation')
if st.button('Analyse text'): st.json(assess(model,text,threshold))
consent=st.checkbox('I have permission to process this recording locally')
f=st.file_uploader('WAV audio (maximum 60 seconds)',type=['wav'],disabled=not consent)
if consent and f and st.button('Analyse audio'):
    try:
        with sf.SoundFile(io.BytesIO(f.getvalue())) as src:
            if src.frames/src.samplerate>60: raise ValueError('Maximum 60 seconds')
            x=prepare(src.read(dtype='float32'),src.samplerate)
        transcribe=asr(); results=[]
        for start,end,chunk in windows(x):
            t=time.perf_counter(); text=transcribe(chunk); result=assess(model,text,threshold)
            results.append({'start':start,'end':end,'processing_seconds':time.perf_counter()-t,**result})
        st.json(results)
    except Exception as e: st.error(f'Processing failed: {e}')
