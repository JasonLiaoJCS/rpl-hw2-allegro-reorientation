"""Validate canonical grasp caches without regenerating or changing them."""
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    results = []
    for name in ('ball', 'cube', 'cylinder'):
        path = Path('src/hw2_dexhand/assets/caches') / f'allegro_{name}_grasp_10k.npy'
        record = {'object': name, 'path': str(path)}
        try:
            data = np.load(path, allow_pickle=False)
            record.update(shape=list(data.shape), dtype=str(data.dtype),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            record['ok'] = bool(data.ndim == 2 and data.shape[0] > 0 and data.shape[1] == 23
                                and np.issubdtype(data.dtype, np.number) and np.isfinite(data).all())
        except (OSError, ValueError, TypeError) as error:
            record.update(ok=False, error=str(error))
        results.append(record)
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(item['ok'] for item in results) else 1)


if __name__ == '__main__':
    main()
