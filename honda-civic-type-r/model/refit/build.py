"""Apply the FK8 exterior refit to the December v3 assembly."""
import argparse
from pathlib import Path
from importlib import import_module

from fk8 import load, save
import finish


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--samples', type=int, default=48, help='Contact shading rays per vertex, 0 to skip')
    ap.add_argument('--passes', nargs='*', default=['front', 'sides', 'rear', 'wheels', 'surfacing'])
    args = ap.parse_args()
    car = load(args.source)
    for name in args.passes:
        print('Refining', name, flush=True)
        import_module(name).apply(car)
    print('Finishing', flush=True)
    finish.apply(car, args.samples)
    print('Encoding', flush=True)
    save(car, args.out)
