"""Workload parsing shared by local checks and gpu benchmark prep."""
import hashlib
import json
from pathlib import Path


def load_workloads(path):
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError('workload definition must be an object')
    if type(data.get('schema_version')) is not int or data['schema_version'] != 1:
        raise ValueError('workload schema_version must be 1')
    if not isinstance(data.get('name'), str) or not data['name']:
        raise ValueError('workload name is required')
    capability = data.get('required_cuda_capability')
    if capability is not None and (not isinstance(capability, list) or len(capability) != 2
            or any(type(v) is not int or v < 0 for v in capability)):
        raise ValueError('required_cuda_capability must be [major, minor]')
    cases = data.get('cases')
    if not isinstance(cases, list) or not cases:
        raise ValueError('at least one workload case is required')
    identities = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError('each workload case must be an object')
        name, shape, seed = (case.get(key) for key in ['id', 'shape', 'seed'])
        if not isinstance(name, str) or not name or name in identities:
            raise ValueError('case ids must be nonempty and unique')
        identities.add(name)
        if (not isinstance(shape, list) or len(shape) != 5
                or any(type(v) is not int or v < 1 for v in shape)):
            raise ValueError('shape must contain positive integers [B,Hq,Hkv,Tk,D]')
        if shape[1] % shape[2] or shape[3] <= 13:
            raise ValueError('Hq must be divisible by Hkv and Tk must exceed the 13-token initial chunk')
        if shape[4] > 256:
            raise ValueError('the current attention contract requires D <= 256')
        if type(seed) is not int or seed < 0:
            raise ValueError('each case requires a nonnegative integer seed')
    return data, {'path': str(path.resolve()), 'sha256': hashlib.sha256(raw).hexdigest(),
                  'definition': data}
