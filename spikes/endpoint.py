"""Spike: how long after speech ends does Moonshine's own pause detection finish a line?"""
import subprocess,time,wave,numpy as np,sys
from moonshine_voice import Transcriber,TranscriptEventListener,get_model_for_language
def say(p):
    subprocess.run(["say","-o","say_e.wav","--data-format=LEI16@16000",p],check=True)
    with wave.open("say_e.wav") as w: a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
    i=np.where(abs(a)>.01)[0]; return a[i[0]:i[-1]+1]
path,arch=get_model_for_language("en"); sil=lambda s:np.zeros(int(16000*s),np.float32); rng=np.random.default_rng(0)
def run(tr,upd,name,a,ends):
    ev=[]; t0=[0]
    class L(TranscriptEventListener):
        def on_line_started(s,e): ev.append((time.perf_counter()-t0[0],"START",e.line.text))
        def on_line_text_changed(s,e): ev.append((time.perf_counter()-t0[0],"text",e.line.text))
        def on_line_completed(s,e): ev.append((time.perf_counter()-t0[0],"DONE",e.line.text,round(e.line.start_time,2),round(e.line.duration,2)))
    st=tr.create_stream(update_interval=upd); st.add_listener(L()); st.start(); t0[0]=time.perf_counter(); n=512
    for k in range(0,len(a),n):
        time.sleep(max(0,t0[0]+min(k+n,len(a))/16000-time.perf_counter())); st.add_audio(a[k:k+n].tolist(),16000)
    st.stop(); st.close(); d=[e for e in ev if e[1]=="DONE"]
    print(f"[{name}] speech ends {[round(x,2) for x in ends]}  done at {[round(e[0],2) for e in d]} (line start,dur {[e[3:] for e in d]}) {[e[2] for e in d]}")
    if "-v" in sys.argv: [print("    %.2f %s %r"%e[:3]) for e in ev]
c=say("Click the search button"); s=say("Click save"); x=say("actually, click cancel")
for opts in ({},{"vad_window_duration":"0.2"},{"vad_threshold":"0.7"}):
  tr=Transcriber(model_path=path,model_arch=arch,options=opts|{"return_audio_data":"false"})
  for upd in (0.1,):
    print("options",opts,"update",upd)
    run(tr,upd,"one",np.r_[sil(.5),c,sil(2)],[.5+len(c)/16000])
    for gap in (.4,1.0):
        a=np.r_[sil(.5),s,sil(gap),x,sil(2)]; run(tr,upd,f"gap {gap}",a,[.5+len(s)/16000,.5+gap+(len(s)+len(x))/16000])
    run(tr,upd,"silence",sil(3),[]); run(tr,upd,"white noise",rng.normal(0,.03,48000).astype(np.float32),[])
    a=np.r_[sil(.5),c,sil(2)]; run(tr,upd,"speech+noise",(a+rng.normal(0,.02,len(a))).astype(np.float32),[.5+len(c)/16000])
  tr.close()
