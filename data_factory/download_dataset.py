"""Install and verify the released AR-GCN-VRP assets from the Hugging Face Hub."""

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download


REPO_ID = 'HamJewel/AR-GCN-VRP'
DATASET_ROOT = Path(__file__).resolve().parents[1] / 'dataset'
QUICKSTART = (
    'SVRP_train/uniform/100/nodes.npy',
    'SVRP_train/uniform/100/tours_TSP_lkh.npy',
    'SVRP_test/uniform/100/nodes.npy',
    'SVRP_test/uniform/100/lengths_TSP_lkh.npy',
)


@dataclass(frozen=True)
class Asset:
    path: str
    size: int
    sha256: str


def read_manifest(manifest_path):
    with open(manifest_path, encoding='utf-8') as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or type(manifest.get('version')) is not int or manifest['version'] != 1:
        raise ValueError('Expected a version 1 dataset manifest.')
    files = manifest.get('files')
    if not isinstance(files, list) or not files:
        raise ValueError('The dataset manifest must contain a nonempty files list.')

    assets = []
    paths = set()
    directories = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError('Each manifest file entry must be an object.')
        path = entry.get('path')
        size = entry.get('size')
        sha256 = entry.get('sha256')
        if not isinstance(path, str) or any(
            not part or part in ('.', '..') or part.endswith(('.', ' '))
            or PureWindowsPath(part).is_reserved() or re.search(r'[\\:*?"<>|\x00-\x1f]', part)
            for part in path.split('/')
        ):
            raise ValueError(f'Invalid dataset path {path!r}.')
        if type(size) is not int or size < 0 or not isinstance(sha256, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', sha256):
            raise ValueError(f'Invalid size or SHA-256 for {path!r}.')
        key = path.casefold()
        parents = {str(parent) for parent in PurePosixPath(key).parents}
        if key in paths or key in directories or paths.intersection(parents):
            raise ValueError(f'Conflicting manifest path {path!r}.')
        paths.add(key)
        directories.update(parents)
        assets.append(Asset(path, size, sha256.lower()))
    return assets


def select_assets(assets, includes):
    if not includes:
        return assets
    selected = set()
    for include in includes:
        prefix = include.rstrip('/')
        matches = [asset for asset in assets if asset.path == prefix or asset.path.startswith(prefix + '/')]
        if not matches:
            raise ValueError(f'No manifest files match {include!r}. Use a dataset-relative path with forward slashes.')
        selected.update(matches)
    return [asset for asset in assets if asset in selected]


def local_path(root, asset):
    target = root.joinpath(*asset.path.split('/'))
    if target.is_symlink() or not target.resolve().is_relative_to(root):
        raise ValueError(f'Unsafe destination for {asset.path!r}.')
    return target


def matches_manifest(path, asset):
    if path.stat().st_size != asset.size:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest() == asset.sha256


def install_assets(root, assets, revision, *, verify_only=False, overwrite=False):
    pending = []
    errors = []
    for asset in assets:
        target = local_path(root, asset)
        if target.is_file():
            if matches_manifest(target, asset):
                continue
            if not overwrite:
                errors.append(f'Size or SHA-256 mismatch: {asset.path}')
                continue
        elif target.exists():
            errors.append(f'Destination is not a regular file: {asset.path}')
            continue
        elif verify_only:
            errors.append(f'Missing: {asset.path}')
            continue
        pending.append(asset)

    if errors:
        if not verify_only:
            errors.append('Use --overwrite to replace mismatched regular files, or choose another --dataset-root.')
        raise ValueError('\n'.join(errors))
    print(f'Verified {len(assets) - len(pending)} existing files in {root}.', flush=True)
    if not pending:
        return

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.ar-gcn-download-', dir=root) as staging_dir:
        for index, asset in enumerate(pending, start=1):
            print(f'[{index}/{len(pending)}] {asset.path}', flush=True)
            staged = Path(hf_hub_download(
                repo_id=REPO_ID, repo_type='dataset', revision=revision,
                filename=f'raw/{asset.path}', local_dir=staging_dir,
            ))
            if not matches_manifest(staged, asset):
                raise ValueError(f'Downloaded file failed verification: {asset.path}')
            target = local_path(root, asset)
            target.parent.mkdir(parents=True, exist_ok=True)
            if overwrite:
                staged.replace(target)
                continue

            # Install the verified file atomically without replacing a concurrent writer's file.
            try:
                if os.name == 'nt':
                    staged.rename(target)  # Windows rename fails if the destination exists.
                else:
                    os.link(staged, target)
            except FileExistsError:
                if target.is_symlink() or not target.is_file() or not matches_manifest(target, asset):
                    raise ValueError(f'Destination changed during download: {asset.path}') from None
            staged.unlink(missing_ok=True)
    print(f'Installed and verified {len(pending)} files in {root}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT,
                        help='Destination directory (default: dataset/ in this checkout).')
    parser.add_argument('--revision', default='main', help='Hub branch, tag or commit (default: main).')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--subset', choices=['quickstart'], help='Select the Uniform-100 STSP quickstart files.')
    selection.add_argument('--include', action='append', metavar='PATH',
                           help='Select a manifest file or directory. May be repeated.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify-only', action='store_true', help='Verify local files without downloading assets.')
    mode.add_argument('--overwrite', action='store_true', help='Replace files that fail verification.')
    args = parser.parse_args()

    try:
        revision = HfApi().dataset_info(REPO_ID, revision=args.revision).sha
        if not revision:
            raise ValueError(f'Could not resolve Hub revision {args.revision!r}.')
        manifest = hf_hub_download(
            repo_id=REPO_ID, repo_type='dataset', revision=revision, filename='manifest.json',
        )
        assets = select_assets(read_manifest(manifest), QUICKSTART if args.subset else args.include)
        print(f'{REPO_ID} at {revision}, {len(assets)} selected files.', flush=True)
        install_assets(args.dataset_root.resolve(), assets, revision,
                       verify_only=args.verify_only, overwrite=args.overwrite)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
