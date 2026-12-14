"""An offline, participant-operated elicitation form and hash-sealed response ledger."""

import json

from .common import KINDS, LOCAL, OUT, digest, rng, save_rows, write
from .language import checker, frames, lexical
from .sites import site

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Collapse · Field radio</title>
<style>
*{box-sizing:border-box}body{background:#f5f2e9;color:#132b30;font:17px/1.5 system-ui;margin:0}main{max-width:760px;margin:auto;padding:5vh 22px}
header,footer,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{border-bottom:1px solid #acb6b5;padding-bottom:15px}header b{letter-spacing:.1em;font-size:15px}
h1{font-size:clamp(28px,5vw,39px);line-height:1.16;letter-spacing:-.03em}p{color:#41555a}
article{background:white;border-left:5px solid #ad5421;padding:20px;margin:24px 0}
#scene{color:#80501d;font-weight:650}#meaning{font-size:21px;margin:12px 0}
textarea{width:100%;margin:8px 0 15px;border:1px solid #7d8f8e;background:white;padding:13px;font:inherit;resize:vertical;border-radius:4px}
button,input{font:inherit;border:1px solid #9cadab;border-radius:5px;background:transparent;padding:9px 16px;color:inherit;cursor:pointer}
#save,#download{background:#114c4d;color:white;border-color:#114c4d}footer{margin-top:30px;padding-top:20px;border-top:1px solid #acb6b5}
small{font-size:14px;color:#41555a}progress{width:100%;height:9px;accent-color:#ad5421}
</style><main><header><b>COLLAPSE / FIELD RADIO</b><span id="count"></span></header>
<h1>How would you say this over the radio?</h1>
<p>Imagine you are the sender. Write one short transmission in your own words. Keep names, signs, numbers, confidence and meaning accurate. Use natural English. Skip any item you prefer.</p>
<progress id="progress" max="300"></progress>
<article><div id="scene"></div><div id="meaning"></div><small id="facts"></small></article>
<label for="reply"><b>Your transmission</b></label><textarea id="reply" rows="4" maxlength="370" spellcheck="true"></textarea>
<div class="row"><button id="prev">Previous</button><button id="skip">Skip</button><button id="save">Save and continue</button></div>
<footer><span id="status" role="status"></span><button id="download">Download responses</button></footer>
<p><small>This page stores drafts in this browser. Download your JSON file and give it to the study organizer. Leave out personal information. To divide the work, use the numbered card selector.</small></p>
<label>Card <input id="jump" min="1" max="300" type="number" value="1"></label>
</main><script>
const deck=DECK, el=s=>document.getElementById(s), key="collapse.human."+deck[0].id;
const saved=JSON.parse(localStorage.getItem(key)||"{}");let i=0;
function show(n){i=(n+deck.length)%deck.length;const d=deck[i],m=Object.keys(saved).length;
el("count").textContent="Card "+(i+1)+" of "+deck.length;el("jump").value=i+1;
el("progress").value=m;el("scene").textContent=d.site+" · "+d.sender;
el("meaning").textContent=d.meaning;el("facts").textContent="Keep these terms   "+d.anchors.join(" · ");
el("reply").value=saved[d.id]||"";el("status").textContent=m+" saved locally"}
el("jump").onchange=()=>show(Math.max(0,Number(el("jump").value)-1));el("prev").onclick=()=>show(i-1);el("skip").onclick=()=>show(i+1);
el("save").onclick=()=>{let t=el("reply").value.trim();if(t.length<8||t===deck[i].meaning){el("status").textContent="Write the message in your own words.";return}
saved[deck[i].id]=t;localStorage.setItem(key,JSON.stringify(saved));show(i+1)};
el("download").onclick=()=>{let url=URL.createObjectURL(new Blob([JSON.stringify(saved,null,2)],{type:"application/json"}));let a=document.createElement("a");a.href=url;a.download="collapse-responses.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),2000)};
show(0)</script></html>"""


def deck():
    cards = []
    for kind in KINDS:
        for i in range(4):
            name = f"{kind}-{i}"
            fs = frames(site(name), "test-new-generator")
            for tag, f in fs.items():
                cards.append(dict(site=name, tag=tag, id=digest("human", name, tag)[:20], **f))
    rng("human", "draw").shuffle(cards)
    return cards[:300]


def form():
    data = deck()
    (OUT / "human-radio.html").write_bytes(PAGE.replace("DECK", json.dumps(data, ensure_ascii=True)).encode())
    save_rows(OUT / "human-prompts.jsonl.gz", data)


def receive():
    cards = {r["id"]: r for r in deck()}
    input_dir = LOCAL / "human"
    input_dir.mkdir(parents=True, exist_ok=True)
    by_id = {}
    for path in sorted(input_dir.glob("*.json")):
        for ident, t in json.loads(path.read_bytes()).items():
            if (
                ident in cards
                and isinstance(t, str)
                and not lexical(cards[ident], t)
                and t.strip() != cards[ident]["meaning"]
            ):
                by_id.setdefault(ident, t.strip())
    accepted = {}
    for j in range(0, len(by_id), 12):
        ids = list(by_id)[j : j + 12]
        _, ok = checker([(cards[i], by_id[i]) for i in ids], ["human", j])
        accepted.update({i: by_id[i] for i, v in zip(ids, ok, strict=True) if v})
    save_rows(LOCAL / "human-approved.jsonl.gz", ({"id": i, "text": t} for i, t in accepted.items()))
    write(
        OUT / "human-status.json",
        {
            "target": 300,
            "received": len(by_id),
            "approved": len(accepted),
            "status": "eligible" if len(accepted) >= 100 else "unevaluated",
            "commitment": digest(accepted),
        },
    )


if __name__ == "__main__":
    form()
