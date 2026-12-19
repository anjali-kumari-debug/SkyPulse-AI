"""M0: replay speech in real time; measure partial and final delay."""
import subprocess, sys, time, wave, numpy as np
from moonshine_voice import Transcriber, TranscriptEventListener, get_model_for_language
PH=["Click the search button","Type hello world in the name field","Scroll down","Click save no cancel","Press enter"]
path,arch=get_model_for_language("en"); print("model",path,arch)
tr=Transcriber(model_path=path,model_arch=arch)
def load(i,p):
    f=f"say_{i}.wav"; subprocess.run(["say","-o",f,"--data-format=LEI16@16000",p],check=True)
    with wave.open(f) as w: a=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16).astype(np.float32)/32768
    idx=np.where(np.abs(a)>0.01)[0]; return a[:idx[-1]+1]   # T0 = last audible sample
for upd in (0.5,0.2,0.1):
    print(f"\nupdate_interval={upd}"); fin=[]
    for i,p in enumerate(PH):
        a=load(i,p); ev=[]
        class L(TranscriptEventListener):
            def on_line_text_changed(self,e): ev.append((time.perf_counter(),e.line.text))
            def on_line_completed(self,e): ev.append((time.perf_counter(),e.line.text))
        st=tr.create_stream(update_interval=upd); st.add_listener(L()); st.start()
        t0=time.perf_counter(); n=800; worst=0
        for k in range(0,len(a),n):
            due=t0+min(k+n,len(a))/16000; time.sleep(max(0,due-time.perf_counter()))
            q=time.perf_counter(); st.add_audio(a[k:k+n].tolist(),16000); worst=max(worst,time.perf_counter()-q)
        end=t0+len(a)/16000; st.stop(); done=time.perf_counter(); st.close()
        fin.append((done-end)*1e3); txt=ev[-1][1] if ev else ""
        first=next((t for t,x in ev if x==txt),done)
        print(f"  final +{fin[-1]:4.0f} ms | final wording first seen {(first-end)*1e3:+5.0f} ms | worst block {worst*1e3:3.0f} ms | {p!r} -> {txt!r}")
    print(f"  final delay p50={np.median(fin):.0f} max={max(fin):.0f} ms")
