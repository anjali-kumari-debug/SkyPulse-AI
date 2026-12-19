"""M0 retry: Groq on the real test page, with hard call and cost caps.
uv run python spikes/groq_retry.py PHASE VARIANT[,VARIANT] ROUNDS"""
import asyncio, base64, json, pathlib, re, sys, time
import httpx2, numpy as np
from skypulse.inference.prompt import build_request
from skypulse.models import Box, Click, Intent, TypeText
from skypulse.providers.browser import BrowserScreen, BrowserSession
from skypulse.providers.mock import MockDesktop
from skypulse.state import StopLatch

MAX_CALLS, MAX_USD = 40, 0.10
here = pathlib.Path(__file__).parent; log = here / "groq_retry.jsonl"
past = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
calls, usd = len(past), sum(r["usd"] for r in past)
key = re.search(r"^GROQ_API_KEY=(.+)$", (here / ".env").read_text(), re.M)[1].strip()
D = MockDesktop(); W, H = 1000, 650
FORMAT = {
 "norm": "bbox_2d is the target's [x1, y1, x2, y2], normalized to 0-1000 on both axes",
 "intent": f"bbox_2d is the target's [x1, y1, x2, y2] in absolute pixels; the image is {W} x {H}",
 "square": f"bbox_2d is the target's [x1, y1, x2, y2] in absolute pixels; the image is {W} x {W}, and the black area at the bottom is padding",
 "pixel": f"bbox_2d is the target's [x1, y1, x2, y2] in absolute pixels; the image is {W} x {H}",
}
SHAPE = """

Reply with one JSON object only, in exactly one of these forms:
{"actions":[{"kind":"click","target_label":"...","bbox_2d":[x1,y1,x2,y2]}]}
{"actions":[{"kind":"type_text","target_label":"...","bbox_2d":[x1,y1,x2,y2],"text":"text to type"}]}
{"actions":[{"kind":"press_key","key":"enter|tab|space|backspace|up|down|left|right"}]}
{"actions":[{"kind":"scroll","direction":"up|down"}]}
{"actions":[{"kind":"none"}]}
{"actions":[{"kind":"stop"}]}
"""
INTENT = """
Before "actions", add "final_intent": the instruction after applying the user's corrections. Examples:
"click open no close" -> {"final_intent":"click close","actions":[...]}
"click the red no the blue one" -> {"final_intent":"click the blue one","actions":[...]}
"click next" -> {"final_intent":"click next","actions":[...]}
"""
def square(jpeg):
    from io import BytesIO
    from PIL import Image
    im = Image.open(BytesIO(jpeg)); out = Image.new("RGB", (W, W)); out.paste(im, (0, 0)); b = BytesIO(); out.save(b, "JPEG", quality=85); return b.getvalue()
typed = TypeText(target_label="Name", box=D.box_for("Name"), text="hello")
saved = Click(target_label="Search", box=D.box_for("Search"))
TASKS = [  # instruction, history, kind, target, text
 ("click the search button", [], "click", "Search", None),
 ("click save no cancel", [], "click", "Cancel", None),
 ("click the delete button", [], "click", "Delete", None),
 ("type hello in the name field", [], "type_text", "Name", "hello"),
 ("scroll down", [], "scroll", None, None),
 ("press tab", [], "press_key", None, None),
 ("click the search button", [saved], "stop", None, None),
]
asha = TypeText(target_label="Name", box=D.box_for("Name"), text="Asha")
VALIDATE = [
 ("click the search button", [], "click", "Search", None),
 ("press save", [], "click", "Save", None),
 ("hit cancel please", [], "click", "Cancel", None),
 ("type good morning in the name field", [], "type_text", "Name", "good morning"),
 ("enter Asha as the name and save", [], "type_text", "Name", "Asha"),
 ("enter Asha as the name and save", [asha], "click", "Save", None),
 ("scroll down", [], "scroll", None, None),
 ("press tab", [], "press_key", None, None),
 ("click the search button", [saved], "stop", None, None),
 ("type hello in the name field", [typed], "stop", None, None),
 ("click save no wait click cancel", [], "click", "Cancel", None),
 ("click search, no, sorry, delete", [], "click", "Delete", None),
]
async def main():
    global calls, usd
    phase, variants, rounds = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
    s = BrowserSession(StopLatch(), headless=True); await s.start(); frame = await BrowserScreen(s).capture(); await s.close()
    rows = []
    async with httpx2.AsyncClient(timeout=30, headers={"Authorization": "Bearer " + key}) as c:
        for _ in range(rounds):
            for v in variants:
                for text, hist, kind, target, want in (TASKS[:4] if phase == "compare" else VALIDATE):
                    if calls >= MAX_CALLS or usd > MAX_USD - 0.004: print("cap reached", calls, round(usd, 4)); return
                    q = build_request(frame, Intent(version=1, utterance_id=1, text=text), hist, len(hist) + 1)
                    body = {"model": "qwen/qwen3.8-27b", "stream": True, "temperature": 0, "max_completion_tokens": 200, "reasoning_effort": "none", "response_format": {"type": "json_object"},
                     "messages": [{"role": "user", "content": [{"type": "text", "text": q.prompt + SHAPE + FORMAT[v] + "." + (INTENT if v in ("intent", "square") else "")}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(square(q.image) if v == "square" else q.image).decode()}}]}]}
                    calls += 1; t = time.perf_counter(); first = None; out = ""; use = {}; err = None
                    async with c.stream("POST", "https://api.groq.com/openai/v1/chat/completions", json=body) as r:
                        if r.status_code != 200: err = f"HTTP {r.status_code}"; await r.aread()
                        else:
                            async for l in r.aiter_lines():
                                if not l.startswith("data:") or "[DONE]" in l: continue
                                d = json.loads(l[5:]); use = (d.get("x_groq") or {}).get("usage") or d.get("usage") or use
                                for ch in d.get("choices", []):
                                    if x := ch["delta"].get("content"): first = first or (time.perf_counter() - t) * 1e3; out += x
                    total = (time.perf_counter() - t) * 1e3
                    cost = use.get("prompt_tokens", 3000) * .8e-6 + use.get("completion_tokens", 200) * 4e-6; usd += cost
                    ok = False; miss = None; a = {}
                    try:
                        a = json.loads(out)["actions"][0]; ok = a["kind"] == kind
                        if target:
                            x1, y1, x2, y2 = a["bbox_2d"]; sy = H if v == "norm" else 1000
                            x, y = (x1 + x2) / 2 * W / 1000, (y1 + y2) / 2 * sy / 1000
                            b = D.box_for(target); bx = [b.x_min * W / 1000, b.y_min * H / 1000, b.x_max * W / 1000, b.y_max * H / 1000]
                            hit = bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3]; miss = [round(x - (bx[0] + bx[2]) / 2), round(y - (bx[1] + bx[3]) / 2)]
                            ok = ok and hit and (want is None or a.get("text") == want)
                        elif kind == "press_key": ok = ok and a.get("key") == "tab"
                        elif kind == "scroll": ok = ok and a.get("direction") == "down"
                    except Exception as e: err = err or type(e).__name__
                    row = dict(phase=phase, variant=v, task=text + (" (done)" if hist else ""), ok=ok, first_ms=first, total_ms=total, usd=cost, error=err, offset=miss, answer=a); rows.append(row)
                    with log.open("a") as f: f.write(json.dumps(row) + "\n")
                    print(f"{v:5} ok={ok!s:5} {total:5.0f} ms offset={miss} {row['task']!r} -> {json.dumps(a)} {err or ''}", flush=True)
                    if err and err.startswith("HTTP"): print("stopping"); return
                    await asyncio.sleep(1)
    for v in variants:
        r = [x for x in rows if x["variant"] == v]; t = [x["total_ms"] for x in r]
        print(f"{v}: {sum(x['ok'] for x in r)}/{len(r)} correct, total p50={np.median(t):.0f} min={min(t):.0f} max={max(t):.0f} ms")
    print(f"used so far: {calls} calls, ${usd:.4f}")
asyncio.run(main())
