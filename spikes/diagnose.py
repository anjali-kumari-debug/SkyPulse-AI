"""M0: raw HTTP timing with no SDK and no retries. Six calls, drawn page only."""
import ast, json, pathlib, time, base64, httpx, cv2, numpy as np
src=pathlib.Path("model.py").read_text(); tree=ast.parse(src)
keep=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name=="page") or (isinstance(n,ast.Assign) and getattr(n.targets[0],"id","") in("BOX","SCHEMA","PROMPT"))]
W,H=1280,800; exec(compile(ast.Module(keep,[]),"model","exec"))
from dotenv import dotenv_values
key=dotenv_values(".env", interpolate=False).get("GEMINI_API_KEY")
if not key: raise SystemExit("Missing GEMINI_API_KEY")
img=page()
U="https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite"
P2=PROMPT.replace("Instruction:","The instruction is raw speech without punctuation and the user may correct themselves; 'A no B' means do B, not A. Instruction:")
cases=[("text only",PROMPT+"Click the search button",False),("image",PROMPT+"Click the search button",True),("image old prompt",PROMPT+"Click save no cancel",True),("image new prompt",P2+"Click save no cancel",True),("text only",PROMPT+"Click the search button",False),("image",PROMPT+"Click the search button",True)]
with httpx.Client(timeout=60,headers={"x-goog-api-key":key}) as c:
    for name,p,im in cases:
        t=time.perf_counter(); r=c.get(U); net=(time.perf_counter()-t)*1e3   # metadata only: warms connection
        parts=[{"text":p}]+([{"inlineData":{"mimeType":"image/jpeg","data":img}}] if im else [])
        body={"contents":[{"role":"user","parts":parts}],"generationConfig":{"responseMimeType":"application/json","responseJsonSchema":SCHEMA,"maxOutputTokens":200,"thinkingConfig":{"thinkingLevel":"minimal"}}}
        t=time.perf_counter(); first=None; out=""; use={}
        with c.stream("POST",U+":streamGenerateContent?alt=sse",json=body) as r:
            hdr=(time.perf_counter()-t)*1e3
            if r.status_code!=200: print(name,r.status_code); time.sleep(13); continue
            for l in r.iter_lines():
                if l.startswith("data:"):
                    d=json.loads(l[5:]); use=d.get("usageMetadata",use)
                    for q in d.get("candidates",[{}])[0].get("content",{}).get("parts",[]):
                        if q.get("text") and not q.get("thought"): first=first or (time.perf_counter()-t)*1e3; out+=q["text"]
        print(f"{name:17} GET={net:4.0f} headers={hdr:5.0f} first={first or -1:5.0f} total={(time.perf_counter()-t)*1e3:5.0f} ms in={use.get('promptTokenCount')} think={use.get('thoughtsTokenCount',0)} | {' '.join(out.split())[:130]}")
        time.sleep(13)
