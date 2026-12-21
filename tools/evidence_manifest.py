"""Record SHA-256 hashes of canonical source and experimental evidence."""
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = [path for folder in ('ai', 'src', 'include', 'tools', 'reports', 'kb', 'kat')
             for path in (ROOT / folder).rglob('*')
             if path.is_file() and '__pycache__' not in path.parts and path.name != 'evidence_manifest.json']
    paths.extend(path for path in ROOT.iterdir()
                 if path.is_file() and (path.suffix in ('.md', '.docx', '.txt', '.csv') or path.name == 'CMakeLists.txt'))
    manifest = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(paths)}
    output = {'python': sys.version, 'platform': platform.platform(), 'sha256': manifest}
    (ROOT / 'reports/evidence_manifest.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(f'Hashed {len(manifest)} files')


if __name__ == '__main__':
    main()
