"""Resolve machine-specific roots and per-clade inputs for this project.

Precedence for each setting: environment variable > ``config.local.yaml`` >
repo-relative default. This keeps a fresh checkout runnable with zero
configuration while letting each machine point at external data/output disks.

Also loads per-clade manifests (``configs/clades/<clade>.yaml``) whose paths may
contain ``${DATA_ROOT}``, ``${OUTPUT_ROOT}``, ``${PROJECT_ROOT}`` or ``${CLADE}``
placeholders.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from string import Template
from typing import Any

def _find_project_root() -> Path:
    env = os.environ.get("GPN_PROJECT_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    return Path.cwd()


PROJECT_ROOT = _find_project_root()
CONFIG_LOCAL = PROJECT_ROOT / "config.local.yaml"
CLADES_DIR = PROJECT_ROOT / "configs" / "clades"

_ENV_KEYS = {
    "data_root": "GPN_DATA_ROOT",
    "output_root": "GPN_OUTPUT_ROOT",
    "venv": "GPN_VENV",
    "gpus": "GPN_GPUS",
}
_DEFAULTS = {
    "data_root": "data-root",
    "output_root": "outputs",
    "venv": ".venv",
    "gpus": "1,2,3",
}


def load_local_config() -> dict[str, Any]:
    """Read ``config.local.yaml`` if present, else an empty mapping."""

    if not CONFIG_LOCAL.is_file():
        return {}
    import yaml

    values = yaml.safe_load(CONFIG_LOCAL.read_text(encoding="utf-8")) or {}
    if not isinstance(values, dict):
        raise ValueError(f"{CONFIG_LOCAL} must contain a YAML mapping")
    return values


def _resolve(key: str) -> str:
    env = os.environ.get(_ENV_KEYS[key])
    if env:
        return env
    local = load_local_config()
    # An explicitly empty value (e.g. ``gpus: ""`` on a CPU-only host) is a
    # deliberate choice and must not fall back to the default.
    if key in local and local[key] is not None:
        return str(local[key])
    return _DEFAULTS[key]


def _as_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def data_root() -> Path:
    return _as_path(_resolve("data_root"))


def output_root() -> Path:
    return _as_path(_resolve("output_root"))


def venv() -> Path:
    return _as_path(_resolve("venv"))


def venv_python() -> Path:
    return venv() / "bin" / "python"


def venv_torchrun() -> Path:
    return venv() / "bin" / "torchrun"


def gpus() -> str:
    return _resolve("gpus")


def nproc() -> int:
    return len([gpu for gpu in gpus().replace(" ", "").split(",") if gpu])


def subprocess_env() -> dict[str, str]:
    """Environment for torchrun subprocesses launched from shell/Python."""

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpus()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def _expand(value: str, clade: str) -> str:
    return Template(value).safe_substitute(
        PROJECT_ROOT=str(PROJECT_ROOT),
        DATA_ROOT=str(data_root()),
        OUTPUT_ROOT=str(output_root()),
        CLADE=clade,
    )


def clade_manifest_path(clade: str) -> Path:
    return CLADES_DIR / f"{clade}.yaml"


def load_clade_manifest(clade: str) -> dict[str, Any]:
    path = clade_manifest_path(clade)
    if not path.is_file():
        raise FileNotFoundError(
            f"No clade manifest for '{clade}': expected {path}. "
            "Create configs/clades/<clade>.yaml (see Gnathostomata.yaml)."
        )
    import yaml

    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(values, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return values


def clade_path(clade: str, key: str) -> Path:
    """Resolve an absolute path field (``element_fas`` / ``tree``) for a clade."""

    manifest = load_clade_manifest(clade)
    aliases = {
        "element_fas": ("element_fas", "element_zip"),
        "element_zip": ("element_zip", "element_fas"),
    }.get(key, (key,))
    for candidate in aliases:
        if candidate in manifest:
            return Path(_expand(str(manifest[candidate]), clade)).expanduser()
    raise KeyError(
        f"Clade '{clade}' manifest has none of {aliases} (expected one of them)"
    )


def clade_thres(clade: str) -> float:
    return float(load_clade_manifest(clade).get("clade_thres", 0.2))


def _print(key: str, clade: str | None) -> None:
    if key == "project_root":
        print(PROJECT_ROOT)
    elif key == "data_root":
        print(data_root())
    elif key == "output_root":
        print(output_root())
    elif key == "venv":
        print(venv())
    elif key == "venv_python":
        print(venv_python())
    elif key == "venv_torchrun":
        print(venv_torchrun())
    elif key == "gpus":
        print(gpus())
    elif key == "nproc":
        print(nproc())
    elif key in {"element_zip", "tree"}:
        if clade is None:
            raise SystemExit(f"--clade is required for '{key}'")
        print(clade_path(clade, key))
    elif key == "clade_thres":
        if clade is None:
            raise SystemExit("--clade is required for 'clade_thres'")
        print(clade_thres(clade))
    else:
        raise SystemExit(f"unknown key: {key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "key",
        choices=[
            "project_root",
            "data_root",
            "output_root",
            "venv",
            "venv_python",
            "venv_torchrun",
            "gpus",
            "nproc",
            "element_zip",
            "tree",
            "clade_thres",
        ],
    )
    parser.add_argument("--clade")
    args = parser.parse_args()
    _print(args.key, args.clade)


if __name__ == "__main__":
    main()
