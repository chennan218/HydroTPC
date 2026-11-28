"""Check pinned upstream bytes; development adapters remain editable."""
import json
import hashlib
from .common import ROOT

def verify():
    root=ROOT
    manifest=json.loads((root/'config/UPSTREAM.json').read_text());count=0
    for name,record in manifest.items():
        for rel,expected in record.get('files_sha256',{}).items():
            path=root/'upstream'/name/rel
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            if actual!=expected:raise ValueError('Upstream source differs: '+str(path))
            count+=1
    print('AUTHOR_SOURCE_HASHES_PASS',count,'files',flush=True)
    return count

if __name__=='__main__':verify()
