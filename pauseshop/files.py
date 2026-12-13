"""
Small helper for saving results without losing earlier ones.

Every script that saves a figure asks free_path() for the file name first, so a second
run never silently overwrites the first run's figure (e.g. a "before" figure kept for the report).
"""
from pathlib import Path


def is_taken(path: Path) -> bool:
    """
    True if something is already saved under this name. The files a script writes next to a
    figure count too: <name>_part1.png (figures split into parts) and <name>_log.csv (logs).
    """
    return (path.exists()
            or path.with_name(f"{path.stem}_part1{path.suffix}").exists()
            or path.with_name(f"{path.stem}_log.csv").exists())


def free_path(path: Path) -> Path:
    """
    Return `path` if the name is free, otherwise the first free numbered version:
        results.png -> results_2.png -> results_3.png -> ...
    Works for folders too (outputs/crops/zidane -> outputs/crops/zidane_2).
    """
    path = Path(path)
    candidate, number = path, 2
    while is_taken(candidate):
        candidate = path.with_name(f"{path.stem}_{number}{path.suffix}")
        number += 1
    return candidate
