"""One immutable name per build. Reserve first, even when two builds start together."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

def allocate():
    parent = ROOT / 'model'
    last = max((int(p.name[1:]) for p in parent.glob('v*')
                if re.fullmatch(r'v[0-9]+', p.name)), default=0)
    while True:
        last += 1
        version = f'v{last:03d}'
        try:
            (parent / version).mkdir()
            (ROOT / 'notes' / version).mkdir(parents=True)
        except FileExistsError:
            continue
        return version

def asset(version, name, directory='model'):
    return ROOT / directory / version / f'{version}-{name}'

def save_note(version, name, image):
    with asset(version, name, 'notes').open('xb') as stream:
        image.save(stream, format='PNG')
