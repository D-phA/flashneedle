"""A candidate must get the same explicit workload as its baseline."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('cache_workloads', ROOT / 'benchmarks/cache_workloads.py')
workloads = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workloads)


def definition():
    return {'schema_version': 1, 'name': 'small',
            'cases': [{'id': 'one', 'shape': [1, 4, 2, 17, 7], 'seed': 42}]}


def test_workload_identity_includes_seed(tmp_path):
    path = tmp_path / 'workloads.json'
    data = definition()
    path.write_text(json.dumps(data))
    parsed, first = workloads.load_workloads(path)
    assert parsed == data
    assert first['definition'] == data
    data['cases'][0]['seed'] += 1
    path.write_text(json.dumps(data))
    _, second = workloads.load_workloads(path)
    assert first['sha256'] != second['sha256']


@pytest.mark.parametrize('problem', ['duplicate', 'shape', 'gqa', 'tokens', 'seed', 'bool', 'capability', 'empty'])
def test_invalid_workloads_rejected(tmp_path, problem):
    data = definition()
    if problem == 'duplicate':
        data['cases'] *= 2
    elif problem == 'shape':
        data['cases'][0]['shape'].pop()
    elif problem == 'gqa':
        data['cases'][0]['shape'][1] = 3
    elif problem == 'tokens':
        data['cases'][0]['shape'][3] = 13
    elif problem == 'seed':
        data['cases'][0]['seed'] = -1
    elif problem == 'bool':
        data['cases'][0]['shape'][0] = True
    elif problem == 'capability':
        data['required_cuda_capability'] = '10.0'
    else:
        data['cases'] = []
    path = tmp_path / 'workloads.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        workloads.load_workloads(path)


def test_blackwell_grid_has_single_request_and_batch_controls():
    data, _ = workloads.load_workloads(ROOT / 'benchmarks/workloads/blackwell-decode.json')
    assert data['required_cuda_capability'] == [10, 0]
    assert len(data['cases']) == 8
    assert {case['shape'][0] == 1 for case in data['cases']} == {False, True}
    assert any(case['shape'][3] % 16 for case in data['cases'])
