"""M0: time Groq Qwen on the drawn test page. Raw HTTP, no retries.
Usage: .venv/bin/python groq_test.py [rounds=2] [seconds_between_calls=22]"""
import ast, json, pathlib, re, sys, time, base64, httpx, cv2, numpy as np
N=int(sys.argv[1]) if len(sys.argv)>1 else 2; GAP=float(sys.argv[2]) if len(sys.argv)>2 else 22
tree=ast.parse(pathlib.Path("model.py").read_text())
keep=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name=="page") or (isinstance(n,ast.Assign) and getattr(n.targets[0],"id","") in("BOX","SCHEMA","TASKS"))]
W,H=1280,800; exec(compile(ast.Module(keep,[]),"model","exec"))
key=dict(l.split("=",1) for l in pathlib.Path(".env").read_text().splitlines() if "=" in l)["GROQ_API_KEY"].strip()
img=page(); U="https://api.groq.com/openai/v1"; M="qwen/qwen3.8-27b"
P=("Return the single computer action for the user's final intent on this screenshot. The instruction is raw speech without punctuation and the user may correct themselves; 'A no B' means do B, not A. "
   "box is the target's [ymin, xmin, ymax, xmax], integers normalized to 0-1000. kind is click, type_text, press_key, scroll or none. ")
J='Reply with JSON only: {"actions":[{"kind":"click","box":[0,0,0,0],"text":""}]}. '
item=SCHEMA["properties"]["actions"]["items"]
TOOL=[{"type":"function","function":{"name":"act","description":"Perform one computer action","parameters":item}}]
rows=[]
with httpx.Client(timeout=60,headers={"Authorization":"Bearer "+key}) as c:
    for k in range(N):
        for mode in ("json","tool"):
            for cmd,want,kind in TASKS:
                t=time.perf_counter(); c.get(U+"/models"); net=(time.perf_counter()-t)*1e3
                body={"model":M,"stream":True,"temperature":0,"max_completion_tokens":200,"reasoning_effort":"none","messages":[{"role":"user","content":[{"type":"text","text":P+(J if mode=="json" else "")+"Instruction: "+cmd},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+img}}]}]}
                if mode=="json": body["response_format"]={"type":"json_object"}
                else: body|={"tools":TOOL,"tool_choice":{"type":"function","function":{"name":"act"}}}
                t=time.perf_counter(); first=None; out=""; use={}
                try:
                    with c.stream("POST",U+"/chat/completions",json=body) as r:
                        h={a:b for a,b in r.headers.items() if a.startswith("x-ratelimit") or a=="retry-after"}
                        if r.status_code!=200: raise RuntimeError(f"{r.status_code} {r.read().decode()[:500]}")
                        for l in r.iter_lines():
                            if not l.startswith("data:") or "[DONE]" in l: continue
                            d=json.loads(l[5:]); use=(d.get("x_groq") or {}).get("usage") or d.get("usage") or use
                            for ch in d.get("choices",[]):
                                de=ch["delta"]; s=de.get("content") or "".join(q["function"].get("arguments") or "" for q in de.get("tool_calls") or [])
                                if s: first=first or (time.perf_counter()-t)*1e3; out+=s
                    total=(time.perf_counter()-t)*1e3; a=json.loads(out); a=a["actions"][0] if mode=="json" else a
                    y0,x0,y1,x1=a["box"]; cx,cy=(x0+x1)/2000*W,(y0+y1)/2000*H; b=BOX[want]
                    hit=a["kind"]==kind and b[0]<=cx<=b[2] and b[1]<=cy<=b[3]; rows.append((mode,first,total,hit))
                    print(f"{mode} GET={net:4.0f} first={first:5.0f} total={total:5.0f} ms hit={hit!s:5} in={use.get('prompt_tokens')} {cmd!r} -> {json.dumps(a)}",flush=True)
                except Exception as x:
                    rows.append((mode,None,None,False)); print(f"{mode} FAILED {cmd!r}: {type(x).__name__}: {str(x)[:500]} out={out[:150]!r}",flush=True)
                time.sleep(GAP)
print(h)
for m in ("json","tool"):
    r=[x for x in rows if x[0]==m]; ok=[x for x in r if x[2]]
    if ok: print(f"{m} n={len(r)} answered={len(ok)} hits={sum(x[3] for x in r)} first p50={np.median([x[1] for x in ok]):.0f} total p50={np.median([x[2] for x in ok]):.0f} max={max(x[2] for x in ok):.0f} ms")
