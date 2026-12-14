"""Build the static writeup from audited mission results and restored sensor replays."""
import argparse
import html
import json
import re
from pathlib import Path
from verify_swarm import NATIVE, ROOT, digest, verified

HERE=ROOT/"competition"
SPACE=HERE/"space"
STAGES={"original":"blind-original-qwen","trained":"blind-cf0s3"}

def inline(s):
    s=html.escape(s)
    s=re.sub(r"\*\*(.+?)\*\*",r"<strong>\1</strong>",s)
    s=re.sub(r"`([^`]+)`",r"<code>\1</code>",s)
    return re.sub(r"\[([^\]]+)\]\((https://[^)]+)\)",r'<a href="\2">\1</a>',s)

def article():
    source=(HERE/"WRITEUP.md").read_text(encoding="utf-8")
    main=source[source.index("A crate is hanging"):]
    sections=[]
    for part in main.strip().split("\n\n"):
        if part.startswith("## "):sections.append("<h2>"+inline(part[3:])+"</h2>")
        elif part.startswith("```mermaid"):sections.append((HERE/"handoff.html").read_text(encoding="utf-8"))
        elif part.startswith("```bash"):sections.append("<pre>"+html.escape(part[7:-3].strip())+"</pre>")
        elif part.startswith("|"):
            lines=part.splitlines()
            parts=[]
            for j,line in enumerate(lines):
                if j==1:continue
                tag="th" if j==0 else "td"
                parts.append("<tr>"+"".join(f"<{tag}>{inline(v.strip())}</{tag}>" for v in line.strip("|").split("|"))+"</tr>")
            sections.append('<div class="scroll"><table>'+"".join(parts)+"</table></div>")
        else:
            sections.append("<p>"+inline(part)+"</p>")
            if part.startswith("The trained team's other miss"):sections.append("<!--explorer-->")
    return "\n".join(sections)

def build(source):
    stats,pairs=verified()
    SPACE.mkdir(parents=True,exist_ok=True)
    records=[]
    manifests={stage:json.loads((NATIVE/stage/"manifest.json").read_bytes())["files"] for stage in STAGES.values()}
    for pair in pairs:
        item={key:pair[key] for key in ["case_id","engine","dock","gate","deadline"]}
        for arm,stage in STAGES.items():
            name=Path(pair[arm+"_replay"]).name
            family="grid-replays" if pair["engine"]=="grid" else "native-replays"
            relative=f"{stage}/{family}/{name}"
            path=source/relative
            if digest(path)!=manifests[stage][relative]:raise ValueError(relative)
            content=path.read_bytes()
            if re.search(rb"(?i)(?:[A-Z]:[\\/]+Users|sk-or-v1-|ghp_[A-Za-z0-9]{20,}|Bearer [A-Za-z0-9_-]{20,}|(?:wk|ws)-[a-z0-9]{20,}|https?://|fetch\()",content):raise ValueError("Check replay privacy "+relative)
            dest=SPACE/"replays"/arm/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(content)
            item[arm]={"dispatch":pair[arm+"_dispatch"],"delivered":pair[arm+"_delivered"],"file":dest.relative_to(SPACE).as_posix()}
        records.append(item)
    template=(HERE/"writeup-template.html").read_text(encoding="utf-8")
    html_text=template.replace("<!--article-->",article()).replace("<!--explorer-->",(HERE/"mission-table.html").read_text(encoding="utf-8")).replace("__MISSION_DATA__",json.dumps(records,separators=(",",":")))
    (SPACE/"index.html").write_bytes(html_text.encode())
    (SPACE/"pairs.json").write_bytes((json.dumps({"counts":stats,"missions":records},indent=2)+"\n").encode())
    print("Verified",len(records),"pairs and",len(records)*2,"replays") # noqa: T201
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("restored",type=Path)
    build(parser.parse_args().restored)
