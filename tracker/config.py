import json
from pathlib import Path
from .color import HSVRange


DEFAULT = {
    'left': {'low': [125, 65, 35], 'high': [170, 255, 255]},
    'right': {'low': [12, 190, 65], 'high': [40, 255, 255]},
    'camera': {'source': '0', 'width': 1280, 'height': 720, 'fps': 30, 'backend': 'msmf'},
    'matching': {'min_area': 250, 'max_nfev': 35},
    'weights': {'housing': 1.0, 'buttons': 0.0, 'occluded': 0.2},
}


def load(path):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else json.loads(json.dumps(DEFAULT))


def save(path, config):
    Path(path).write_text(json.dumps(config, indent=2), encoding='utf-8')


def color_range(config, side):
    return HSVRange(tuple(config[side]['low']), tuple(config[side]['high']))
