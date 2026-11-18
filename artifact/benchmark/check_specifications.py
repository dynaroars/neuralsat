import argparse
import csv
from pathlib import Path

import vnnlib
from neuralsat import Specification
from artifact.support.vnnlib_fingerprint import neuralsat_fingerprint, official_fingerprint


def check_file(path: Path) -> dict:
    # Compare one imported specification with the official parser's independent structural fingerprint.
    result = {'path': str(path)}
    try:
        reference = vnnlib.parse_query_file(str(path))
    except Exception as error:
        return dict(result, status='reference_error', error=str(error))
    try:
        spec = Specification.from_vnnlib(path)
        original = [official_fingerprint(assertion.expr) for assertion in reference.assertions]
        translated = [neuralsat_fingerprint(assertion) for assertion in spec.assertions]
        if original != translated:
            return dict(result, status='mismatch', error='Assertion structure or literals differ.')
        original_ports = [(net.name, value.name, value.dtype.name, tuple(value.shape), value.kind.name)
                          for net in reference.networks for value in (*net.inputs, *net.outputs)]
        translated_ports = [(net.name, value.name, value.dtype, value.shape, value.kind)
                            for net in spec.declarations for value in (*net.inputs, *net.outputs)]
        if original_ports != translated_ports:
            return dict(result, status='mismatch', error='Tensor declarations differ.')
        return dict(result, status='matched', assertions=len(spec.assertions), symbols=len(spec.symbols))
    except NotImplementedError as error:
        return dict(result, status='unsupported', error=str(error))
    except Exception as error:
        return dict(result, status='adapter_error', error=str(error))


def main() -> None:
    # Audit selected benchmark specifications against the official parser and print comparison results.
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--per-category', type=int, default=3)
    parser.add_argument('--max-bytes', type=int, default=4_000_000)
    args = parser.parse_args()
    if args.per_category < 1 or args.max_bytes < 1:
        parser.error('Selection limits must be positive.')
    results = []
    with args.manifest.open() as stream:
        categories = list(csv.DictReader(stream))
    for category in categories:
        manifest = Path(category['instances_csv'])
        paths = set()
        with manifest.open() as stream:
            for row in csv.reader(stream):
                paths.add(manifest.parent / row[1])
        selected = 0
        for path in sorted(paths):
            if selected == args.per_category:
                break
            if path.stat().st_size > args.max_bytes:
                results.append(dict(category=category['category'], path=str(path), status='size_skipped'))
                continue
            results.append(dict(category=category['category'], **check_file(path)))
            selected += 1
        if selected == 0:
            results.append(dict(category=category['category'], status='no_selected_file'))
    counts = {}
    for result in results:
        counts[result['status']] = counts.get(result['status'], 0) + 1
    print(f'VNNLIB parser: {vnnlib.__version__}')
    for result in results:
        detail = result.get('error', '').replace('\n', ' ')
        print(f"{result['status']}: {result['category']} {result.get('path', '')} {detail}".rstrip())
    for status, count in sorted(counts.items()):
        print(f'{status}: {count}')
    if any(counts.get(status, 0) for status in ('mismatch', 'adapter_error')):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
