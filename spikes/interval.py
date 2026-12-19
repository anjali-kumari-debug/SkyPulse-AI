"""Spike: cost and benefit of a shorter transcription_interval and VAD window."""
import sys,time,numpy as np
exec(open("endpoint.py").read().split("for opts in")[0])
import moonshine_voice.transcriber as T
cost=[]; orig=T.Stream.update_transcription
def timed(self,flags=0):
    t=time.perf_counter(); r=orig(self,flags); cost.append((time.perf_counter()-t)*1e3); return r
T.Stream.update_transcription=timed
one=np.r_[sil(.5),c,sil(1.5)]; gap=np.r_[sil(.5),s,sil(.4),x,sil(1.5)]
for iv,win in ((.25,.5),(.1,.5),(.1,.3),(.1,.2)):
    tr=Transcriber(model_path=path,model_arch=arch,options={"return_audio_data":"false","transcription_interval":str(iv),"vad_window_duration":str(win)})
    print("== interval",iv,"vad window",win,flush=True); cost.clear()
    run(tr,iv,"one",one,[.5+len(c)/16000]); run(tr,iv,"gap .4",gap,[.5+len(s)/16000,.9+(len(s)+len(x))/16000])
    k=np.array(cost); print("pass ms p50 %.0f p95 %.0f max %.0f, n=%d, busy %.0f%%"%(*np.percentile(k,[50,95]),k.max(),len(k),k.sum()/10/((len(one)+len(gap))/16000)),flush=True); tr.close()
