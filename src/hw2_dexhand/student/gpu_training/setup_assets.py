"""Create a verified training-only asset copy; never modify official inputs."""
from __future__ import annotations
import argparse
import difflib
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

NOSLIP = re.compile(r'\s+noslip_(iterations|tolerance)="[^"]*"')
TENNIS_BALL = 'robots/allegro_hand/assets/ycb/056_tennis_ball'
TEXT_ASSETS = {TENNIS_BALL + '.urdf'} | {
    f'{TENNIS_BALL}/google_16k/{name}' for name in (
        'nontextured.ply', 'textured.dae', 'textured.mtl', 'textured.obj',
        'textured.obj.mtl', 'textured_vhacd.obj',
    )
}


def payloads(source: Path) -> dict[str, bytes]:
    result = {}
    for path in sorted(source.rglob('*')):
        rel = path.relative_to(source)
        if not path.is_file() or 'caches' in rel.parts or path.match('tmp*.xml'):
            continue
        result[rel.as_posix()] = path.read_bytes()
    return result


def transformed(original: dict[str, bytes]) -> dict[str, bytes]:
    # Match the original launcher's Path.read_text/write_text universal newlines.
    return {name: NOSLIP.sub('', data.decode('utf-8').replace('\r\n','\n').replace('\r','\n')).encode('utf-8')
            if name.endswith('.xml') and b'noslip' in data else data
            for name, data in original.items()}


def manifest(source: Path) -> dict:
    original = payloads(source)
    copied = transformed(original)
    sha = lambda data: hashlib.sha256(data).hexdigest()
    canonical = lambda name, data: data.decode('utf-8').replace('\r\n','\n').replace('\r','\n').encode('utf-8') if name.endswith('.xml') else data
    return {'change': 'Remove only noslip_iterations and noslip_tolerance in training XML copies; modified XML uses LF as in the original Linux launcher.',
            'excluded': ['caches/', 'tmp*.xml'],
            'sha_note': 'Raw hashes describe captured bytes. XML LF hashes also allow verification after Git/OS newline conversion; never ignore other differences.',
            'files': {name: {'official_sha256': sha(data), 'training_sha256': sha(copied[name]),
                             'official_lf_sha256':sha(canonical(name,data)),
                             'training_lf_sha256':sha(canonical(name,copied[name]))}
                      for name, data in original.items()}}


def matching_assets(actual: dict[str, bytes], expected: dict[str, bytes]) -> bool:
    if actual.keys() != expected.keys():
        return False
    for name, data in actual.items():
        reference = expected[name]
        if data == reference:
            continue
        if name not in TEXT_ASSETS and not name.endswith('.xml'):
            return False
        if name.endswith('.ply') and not (
            b'format ascii 1.0' in data[:128].splitlines()
            and b'format ascii 1.0' in reference[:128].splitlines()
        ):
            return False
        if data.replace(b'\r\n', b'\n') != reference.replace(b'\r\n', b'\n'):
            return False
    return True


def build_copy(source: Path, destination: Path) -> Path:
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Training copy must be separate from the official asset tree.')
    expected = transformed(payloads(source))
    if destination.exists():
        if not matching_assets(payloads(destination), expected):
            raise FileExistsError(f'Refusing to overwrite a different existing asset tree: {destination}')
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=destination.name+'.', dir=destination.parent))
    try:
        for name, data in expected.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        # rename fails rather than overwrites a concurrent/nonempty tree.
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def write_evidence(source: Path, directory: Path):
    original = payloads(source); copied = transformed(original)
    diff = ''.join(''.join(difflib.unified_diff(
        data.decode('utf-8').replace('\r\n','\n').replace('\r','\n').splitlines(keepends=True), copied[name].decode('utf-8').splitlines(keepends=True),
        fromfile='official/'+name, tofile='training/'+name))
        for name, data in original.items() if data != copied[name])
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'noslip.patch').write_text(diff, encoding='utf-8')
    (directory/'asset_manifest.json').write_text(json.dumps(manifest(source), indent=2)+'\n', encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    args=parser.parse_args()
    import hw2_dexhand
    print(build_copy(Path(hw2_dexhand.ASSETS_ROOT), args.destination))


if __name__ == '__main__':
    main()
