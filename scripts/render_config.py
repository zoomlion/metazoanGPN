"""Render a training profile template into a concrete YAML for one clade.

The maintained training entry point (``gpn star train <yaml>``) does not expand
environment variables, so machine-specific roots are substituted here and the
result is written to ``configs/_generated/`` (git-ignored) before launch.

Placeholders available in the template::

    ${PROJECT_ROOT}  ${DATA_ROOT}  ${OUTPUT_ROOT}  ${CLADE}  ${CLADE_THRES}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from string import Template

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

GENERATED_DIR = paths.PROJECT_ROOT / "configs" / "_generated"


def _default_output(clade: str, profile: Path) -> Path:
    stem = profile.name
    for suffix in (".tmpl", ".yaml", ".yml"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return GENERATED_DIR / f"{clade}__{stem}.yaml"


def render(
    profile: Path,
    clade: str,
    *,
    data_root: Path | None = None,
    output_root: Path | None = None,
    clade_thres: float | None = None,
) -> str:
    if clade_thres is None:
        try:
            clade_thres = paths.clade_thres(clade)
        except FileNotFoundError:
            clade_thres = 0.2
    substitutions = {
        "PROJECT_ROOT": str(paths.PROJECT_ROOT),
        "DATA_ROOT": str(data_root or paths.data_root()),
        "OUTPUT_ROOT": str(output_root or paths.output_root()),
        "CLADE": clade,
        "CLADE_THRES": str(clade_thres),
    }
    return Template(profile.read_text(encoding="utf-8")).safe_substitute(
        substitutions
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="training profile template")
    parser.add_argument("--clade", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()

    rendered = render(
        args.profile,
        args.clade,
        data_root=args.data_root,
        output_root=args.output_root,
    )
    output = args.output or _default_output(args.clade, args.profile)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
