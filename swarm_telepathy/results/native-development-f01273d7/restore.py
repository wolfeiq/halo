"""Restore a native study evidence bundle to a chosen folder and verify each file."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage')
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    base=Path(__file__).resolve().parent
    folder=(base/args.stage).resolve()
    if folder.parent!=base:raise ValueError('Choose a stage listed in the study directory')
    index=json.loads((folder/'manifest.json').read_bytes())
    def sha(b):return hashlib.sha256(b).hexdigest()
    pieces=[]
    for part in index['parts']:
        data=(folder/part['name']).read_bytes()
        if sha(data)!=part['sha256']:raise ValueError(part['name'])
        pieces.append(data)
    packed=b''.join(pieces)
    if sha(packed)!=index['archive_sha256']:raise ValueError('Archive hash')
    dest=args.destination.resolve();observed=set()
    with tarfile.open(fileobj=io.BytesIO(packed),mode='r:xz') as t:
        for m in t:
            p=(dest/m.name).resolve()
            if not m.isfile() or not p.is_relative_to(dest) or m.name not in index['files'] or m.name in observed:raise ValueError(m.name)
            data=t.extractfile(m).read()
            if sha(data)!=index['files'][m.name]:raise ValueError(m.name)
            if p.exists() and p.read_bytes()!=data:raise FileExistsError(p)
            p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists():p.write_bytes(data)
            observed.add(m.name)
    if observed!=set(index['files']):raise ValueError('Incomplete archive')
    print(f'{len(observed)} files verified in {dest}')
if __name__=='__main__':main()

