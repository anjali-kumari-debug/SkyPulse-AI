"""M0: time MSS capture. Pixels stay in memory; nothing is saved."""
import time, cv2, mss, numpy as np
def ms(v): return f"p50={np.percentile(v,50):.1f} p95={np.percentile(v,95):.1f} max={max(v):.1f} ms"
with mss.MSS() as s:
    mon = s.monitors[1]
    print("monitor", mon)
    patch = dict(left=mon["left"]+300, top=mon["top"]+300, width=200, height=100)
    s.grab(mon)
    full, small, diff, jpg = [], [], [], []
    for _ in range(60):
        t=time.perf_counter(); im=np.asarray(s.grab(mon)); full.append((time.perf_counter()-t)*1e3)
        t=time.perf_counter(); cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGRA2GRAY),(320,208),interpolation=cv2.INTER_AREA); diff.append((time.perf_counter()-t)*1e3)
        t=time.perf_counter(); ok,b=cv2.imencode(".jpg",im[:,:,:3],[1,80]); jpg.append((time.perf_counter()-t)*1e3)
        t=time.perf_counter(); s.grab(patch); small.append((time.perf_counter()-t)*1e3)
    print("image", im.shape, "std (0 means blank)", round(float(im[:,:,:3].std()),1), "jpeg KB", len(b)//1024)
    for n,v in [("full grab",full),("target patch grab",small),("thumbnail",diff),("jpeg encode",jpg)]: print(f"{n:18}", ms(v))
