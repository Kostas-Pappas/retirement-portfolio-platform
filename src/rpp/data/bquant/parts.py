"""Split a bundle zip into smaller zips, because BQuant files leave through a browser link.

Every part is an ordinary zip with whole files of the same bundle folder. ``rpp ingest`` takes
the parts together, in any order, and the manifest's checksums show if one is missing.
"""

from __future__ import annotations

import zipfile
from pathlib import Path


def split_zip(archive: Path, max_bytes: int) -> list[Path]:
    """Write ``<name>-part1of3.zip`` and so on next to ``archive``; one part if it is small."""
    with zipfile.ZipFile(archive) as zf:
        groups: list[list[zipfile.ZipInfo]] = [[]]
        size = 0
        for info in zf.infolist():
            if groups[-1] and size + info.compress_size > max_bytes:
                groups.append([])
                size = 0
            groups[-1].append(info)
            size += info.compress_size
        out = []
        for k, group in enumerate(groups, 1):
            p = archive.with_name(f"{archive.stem}-part{k}of{len(groups)}.zip")
            with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as part:
                for info in group:
                    part.writestr(info.filename, zf.read(info))
            out.append(p)
    return out
