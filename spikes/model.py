"""M0: time Gemini on a synthetic page. Sends no real screen content.
Usage: .venv/bin/python model.py [calls_per_resolution=2] [seconds_between_calls=13]
Reads GEMINI_API_KEY from spikes/.env or the environment. Never prints it."""
import base64, json, os, pathlib, sys, time
import cv2, numpy as np
N=int(sys.argv[1]) if len(sys.argv)>1 else 2
GAP=float(sys.argv[2]) if len(sys.argv)>2 else 13
MODEL="gemini-3.5-flash-lite"; W,H=1280,800
env=pathlib.Path(__file__).with_name(".env")
if env.exists():
    for line in env.read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="): os.environ["GEMINI_API_KEY"]=line.split("=",1)[1].strip().strip("\"'")
if not os.environ.get("GEMINI_API_KEY"): sys.exit("No GEMINI_API_KEY found. Add it to spikes/.env")

BOX={"Search":(980,60,1100,100),"Save":(200,600,300,640),"Cancel":(330,600,430,640),"Name field":(200,250,700,290)}
def page():
    im=np.full((H,W,3),250,np.uint8)
    cv2.putText(im,"SkyPulse test page",(60,90),0,1,(40,40,40),2)
    for n,(a,b,c,d) in BOX.items():
        cv2.rectangle(im,(a,b),(c,d),(255,255,255) if "field" in n else (225,200,170),-1); cv2.rectangle(im,(a,b),(c,d),(90,90,90),1)
        cv2.putText(im,"Name" if "field" in n else n,(a+12,(b-10) if "field" in n else b+27),0,.6,(20,20,20),1)
    return base64.b64encode(cv2.imencode(".jpg",im,[1,85])[1].tobytes()).decode()
SCHEMA={"type":"object","required":["actions"],"properties":{"actions":{"type":"array","maxItems":1,"items":{"type":"object","required":["kind","box"],
 "properties":{"kind":{"type":"string","enum":["click","type_text","press_key","scroll","none"]},"box":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4},"text":{"type":"string"}}}}}}
TASKS=[("Click the search button","Search","click"),("Click save no cancel","Cancel","click"),("Type hello world in the name field","Name field","type_text")]
PROMPT="Return the single computer action for the user's final intent. box is the target's [ymin, xmin, ymax, xmax] normalized to 0-1000. Instruction: "
from google import genai
client=genai.Client(); img=page(); rows=[]
for res in ("low","medium","high"):
    for k in range(N):
        for cmd,want,kind in TASKS:
            t0=time.perf_counter(); first=None; out=""
            try:
                for e in client.interactions.create(model=MODEL,stream=True,store=False,
                    input=[{"type":"text","text":PROMPT+cmd},{"type":"image","data":img,"mime_type":"image/jpeg","resolution":res}],
                    response_format={"type":"text","mime_type":"application/json","schema":SCHEMA},
                    generation_config={"thinking_level":"minimal","max_output_tokens":200}):
                    txt=getattr(getattr(e,"delta",None),"text",None)
                    if e.event_type=="step.delta" and txt: first=first or time.perf_counter(); out+=txt
                total=(time.perf_counter()-t0)*1e3
                a=json.loads(out)["actions"][0]; y0,x0,y1,x1=a["box"]; cx,cy=(x0+x1)/2000*W,(y0+y1)/2000*H
                b=BOX[want]; hit=a["kind"]==kind and b[0]<=cx<=b[2] and b[1]<=cy<=b[3]
                rows.append((res,(first-t0)*1e3,total,hit)); print(f"{res:6} first={rows[-1][1]:5.0f} total={total:5.0f} ms hit={hit} {cmd!r}")
            except Exception as x:
                rows.append((res,None,None,False)); print(f"{res:6} FAILED {cmd!r}: {type(x).__name__}: {str(x)[:300]}")
            time.sleep(GAP)
for res in ("low","medium","high"):
    r=[x for x in rows if x[0]==res]; ok=[x for x in r if x[2]]
    if ok: print(f"{res:6} n={len(r)} answered={len(ok)} hits={sum(x[3] for x in r)} first p50={np.median([x[1] for x in ok]):.0f} total p50={np.median([x[2] for x in ok]):.0f} ms")
