"""Verify the downloaded public source tree against its own SHA-256 manifest."""
import hashlib
import json
from pathlib import Path


def verify(root):
    manifest = json.loads((root / 'PUBLIC_RELEASE_MANIFEST.json').read_text())
    for name, expected in manifest['files_sha256'].items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Missing or modified release member: ' + name)
    expected = set(manifest['files_sha256']) | {'PUBLIC_RELEASE_MANIFEST.json'}
    observed = {p.relative_to(root).as_posix() for p in root.rglob('*')
                if p.is_file() and not any(x in ('__pycache__', '.pytest_cache', 'outputs', '.git')
                                             for x in p.relative_to(root).parts)
                and not p.name.endswith(('.pyc', '.log'))}
    if expected != observed:
        raise ValueError('Unlisted or missing files: ' + str(sorted(expected ^ observed)))
    print('PUBLIC_RELEASE_PASS', len(manifest['files_sha256']), 'files')


if __name__ == '__main__':
    verify(Path(__file__).resolve().parents[1])
