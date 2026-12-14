"""Offline view of measured oracle completions. No solver or scoring runs in the browser."""

import csv
import json

from .amendment import DEST
from .common import write_once

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Collapse · Oracle feasibility</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f4ef;color:#162e35;font:16px/1.48 system-ui,sans-serif}
main{width:min(1120px,94%);margin:32px auto}h1{font-size:clamp(29px,4.1vw,48px);letter-spacing:-.04em;margin:12px 0;line-height:1.15}
.eyebrow{letter-spacing:.13em;font-weight:700;font-size:12px}.summary{max-width:830px;margin:12px 0 24px;color:#425758}
section{background:white;border:1px solid #d5dad6;padding:clamp(14px,2.4vw,27px);border-radius:8px}
.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:end}select{font:inherit;border:1px solid #aeb8ba;background:#fff;padding:6px;color:inherit;border-radius:4px}
label{display:grid;gap:5px;font-weight:600;font-size:14px}.slider{flex:1;min-width:170px}input{width:100%;accent-color:#136e64;margin:8px 0}
.grid{display:grid;grid-template-columns:repeat(4,1fr);margin:24px 0 4px;gap:14px}.value{font-size:clamp(21px,3vw,34px);font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.025em}
small{font-size:13px;color:#465b62}.viz{overflow:auto}svg{width:100%;min-width:615px;display:block;font:14px system-ui}
#note{padding:14px 18px;background:#eff6f2;border-left:4px solid #15776c;margin:12px 0 2px}
footer{padding:17px 2px;color:#52686a;font-size:14px}a{color:#145c63}
@media(max-width:770px){.grid{grid-template-columns:1fr 1fr}}
</style>
<main><div class="eyebrow">COLLAPSE / AMENDMENT 1 &nbsp; · &nbsp; DEVELOPMENT ONLY</div>
<h1>How far can more time take the oracle?</h1>
<p class="summary">The frozen oracle completed 1,522 of 3,200 validation missions under the registered deadlines. Moving every deadline to the 230-tick battery limit would rescue 109. The study stopped before fitting.</p>
<section><div class="controls">
<label>Population<select id="part"><option value="validation">Validation</option><option value="train">Training sample</option></select></label>
<label>Subgroup<select id="group"><option value="all">All missions</option><optgroup label="Site type"><option value="mine">Mine</option><option value="metro">Metro</option><option value="office">Office</option><option value="cave">Cave</option></optgroup><optgroup label="Rule stratum"><option value="kit">Kit</option><option value="exclusion">Exclusion</option><option value="order">Order</option><option value="clearance">Clearance</option></optgroup></select></label>
<label class="slider"><span>Common deadline · <output id="tick">230</output> ticks</span><input id="limit" type="range" min="0" max="230" step="1" value="230"></label></div>
<div class="grid" aria-live="polite">
<div><small>Registered deadlines</small><div class="value" id="base"></div><small id="baseN"></small></div>
<div><small>At selected tick</small><div class="value" style="color:#136e64" id="rate"></div><small id="rateN"></small></div>
<div><small>At battery limit</small><div class="value" id="ceiling"></div><small id="ceilingN"></small></div>
<div><small>Gap to 90% at selected tick</small><div class="value" style="color:#a24528" id="gap"></div><small>additional successes needed</small></div>
</div>
<div class="viz"><svg viewBox="0 0 920 348" id="plot" role="img" aria-label="Cumulative fraction of missions served by the oracle against elapsed ticks"></svg></div>
<p id="note"></p></section>
<footer>Only the deadline varies in this diagnostic. The same routes, eight-decision limit and 230-tick energy budget apply. The 70% stop rule applies to the full validation split at its original deadlines. The slider changes only this view. <a href="deadlines.csv">Full distribution</a> · <a href="metrics.csv">B0 and B1 metrics</a></footer>
</main><script>
const data=DATA_HERE, el=id=>document.getElementById(id);
function update(){
const p=el('part').value,g=el('group').value,i=+el('limit').value,d=data[p+'/'+g],n=d.n,f=d.c,k=f[i],m=f[230];
el('tick').textContent=i;
for (const [id,count] of [['base',d.base],['rate',k],['ceiling',m]]) {
 el(id).textContent=(count*100/n).toFixed(2)+'%';el(id+'N').textContent=count.toLocaleString('en-US')+' / '+n.toLocaleString('en-US');
}
el('gap').textContent=Math.max(0,Math.ceil(n*0.9)-k).toLocaleString('en-US');
const X=t=>58+835*t/230,Y=r=>288-r*260;
let svg='';
for(const pct of [0,20,40,60,80,100]){
let y=Y(pct/100);svg+='<path d="M58 '+y+'H893" stroke="#dee5e5"/><text x="49" y="'+(y+5)+'" text-anchor="end" fill="#466268">'+pct+'%</text>'}
for(const t of [0,30,60,90,120,150,180,210,230]){
svg+='<text x="'+X(t)+'" y="310" text-anchor="middle" fill="#466268">'+t+'</text>'}
svg+='<text x="472" y="337" text-anchor="middle" fill="#466268">Elapsed mission ticks</text>';
let path='M58 288'+f.map((z,j)=>'H'+X(j).toFixed(2)+'V'+Y(z/n).toFixed(2)).join('');
svg+='<path fill="#d9efe8" d="'+path+'V288Z"/><path fill="none" stroke="#12665b" stroke-width="2.5" d="'+path+'"/>';
for (const [r,label,color] of [[.9,'90% target','#a24528'],[.7,'70% reference','#796030']]){
svg+='<path stroke="'+color+'" stroke-dasharray="5 5" d="M58 '+Y(r)+'H893"/><text x="71" y="'+(Y(r)-6)+'" fill="'+color+'">'+label+'</text>'}
svg+='<path d="M'+X(i)+' 28V288" stroke="#173b44" stroke-dasharray="3 4"/><circle cx="'+X(i)+'" cy="'+Y(k/n)+'" r="5" fill="#173b44"/>';
el('plot').innerHTML=svg;
el('note').textContent='By tick '+d.p90+', 90% of the '+m+' missions that can finish with the frozen oracle have finished. The other '+(n-m)+' missions remain in the denominator. '+d.disconnected+' of the '+n+' missions have no route past permanent obstacles.';
}
for(const id of ['part','group','limit'])el(id).addEventListener('input',update);update();
</script></html>"""


def render():
    report = json.loads((DEST / "feasibility-summary.json").read_bytes())
    data = {}
    with (DEST / "metrics.csv").open() as source:
        for row in csv.DictReader(source):
            if row["arm"] != "B0" or row["group"] == "site":
                continue
            key = row["split"] + "/" + row["stratum"]
            v = report["timing"][key]
            data[key] = {
                "n": v["n"],
                "base": int(row["success"]),
                "c": [],
                "p90": v["finish_quantiles_successes_only"]["p90"],
                "disconnected": v["disconnected"],
            }
    with (DEST / "deadlines.csv").open() as source:
        for row in csv.DictReader(source):
            v = data[row["split"] + "/" + row["stratum"]]
            assert len(v["c"]) == int(row["tick"])
            v["c"].append(int(row["cumulative_completions"]))
    assert all(len(v["c"]) == 231 for v in data.values())
    write_once(
        DEST / "deadline-view.html", PAGE.replace("DATA_HERE", json.dumps(data, separators=(",", ":"))).encode()
    )


if __name__ == "__main__":
    render()
