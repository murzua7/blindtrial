"""Universal ephemeral adapter shim for auditing arbitrary research repositories.

Allows any repository (Python script, Python `module:function` entrypoint, R script,
Julia script, compiled binary, or custom CLI command with micro-slice environment
overrides) to run seamlessly inside BlindTrial's isolated containers (`bwrap`/`docker`)
without requiring researchers to rewrite their existing entrypoints.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from blindtrial.config import TargetSpec

ADAPTER_FILENAME = "_blindtrial_adapter.py"
_SKIP_COPY_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
    }
)


def build_adapter_source(target: TargetSpec) -> str:
    """Generate a self-contained pure-stdlib Python shim bridging BlindTrial to `target`."""
    payload = {
        "script": target.script,
        "command": list(target.command),
        "entrypoint": target.entrypoint,
        "env": dict(target.env),
    }
    payload_json = json.dumps(payload, sort_keys=True)
    return (
        "#!/usr/bin/env python3\n"
        '"""Ephemeral BlindTrial adapter bridging --data/--out/--seed to target config."""\n'
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "import importlib\n"
        "import inspect\n"
        "import json\n"
        "import os\n"
        "import subprocess\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        f"_CFG = json.loads({payload_json!r})\n\n"
        "def _parse_last_json_dict(stdout_text: str) -> dict | None:\n"
        "    for line in reversed(stdout_text.splitlines()):\n"
        "        stripped = line.strip()\n"
        "        if not stripped.startswith('{'):\n"
        "            continue\n"
        "        try:\n"
        "            obj = json.loads(stripped)\n"
        "        except json.JSONDecodeError:\n"
        "            continue\n"
        "        if isinstance(obj, dict):\n"
        "            return obj\n"
        "    return None\n\n"
        "def _run_entrypoint(ep: str, repo_dir: Path, data_path: str, out_path: str, seed: int)"
        " -> int:\n"
        "    for p in (repo_dir, repo_dir / 'src'):\n"
        "        ps = str(p)\n"
        "        if p.is_dir() and ps not in sys.path:\n"
        "            sys.path.insert(0, ps)\n"
        "    mod_name, fn_name = ep.split(':', 1)\n"
        "    mod = importlib.import_module(mod_name)\n"
        "    fn = getattr(mod, fn_name)\n"
        "    sig = inspect.signature(fn)\n"
        "    params = list(sig.parameters.values())\n"
        "    kwargs = {}\n"
        "    data_keys = {'data', 'data_path', 'path', 'csv_path', 'input_path'}\n"
        "    out_keys = {'out', 'out_path', 'output_path'}\n"
        "    seed_keys = {'seed', 'random_seed', 'random_state'}\n"
        "    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)\n"
        "    for p in params:\n"
        "        if p.name in data_keys:\n"
        "            kwargs[p.name] = data_path\n"
        "        elif p.name in out_keys:\n"
        "            kwargs[p.name] = out_path\n"
        "        elif p.name in seed_keys:\n"
        "            kwargs[p.name] = seed\n"
        "    if kwargs:\n"
        "        res = fn(**kwargs)\n"
        "    elif has_var_kw:\n"
        "        res = fn(data=data_path, out=out_path, seed=seed)\n"
        "    elif len(params) == 1:\n"
        "        res = fn(data_path)\n"
        "    elif len(params) == 2:\n"
        "        res = fn(data_path, seed)\n"
        "    elif len(params) >= 3:\n"
        "        res = fn(data_path, out_path, seed)\n"
        "    else:\n"
        "        res = fn()\n"
        "    out_p = Path(out_path)\n"
        "    if isinstance(res, dict):\n"
        "        out_p.parent.mkdir(parents=True, exist_ok=True)\n"
        "        out_p.write_text(json.dumps(res, allow_nan=False) + '\\n', encoding='utf-8')\n"
        "        return 0\n"
        "    if out_p.is_file() and out_p.read_text(encoding='utf-8').strip():\n"
        "        return 0\n"
        "    sys.stderr.write(\n"
        "        f'BlindTrial adapter: entrypoint {ep!r} neither returned a dict '\n"
        "        f'nor wrote {out_p}\\n'\n"
        "    )\n"
        "    return 1\n\n"
        "def main() -> int:\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--data', required=True)\n"
        "    parser.add_argument('--out', required=True)\n"
        "    parser.add_argument('--seed', type=int, default=0)\n"
        "    args, extra = parser.parse_known_args()\n"
        "    repo_dir = Path(__file__).resolve().parent\n"
        "    env = dict(os.environ)\n"
        "    env.setdefault('PATH', '/usr/bin:/bin')\n"
        "    for k, v in _CFG['env'].items():\n"
        "        env[str(k)] = str(v)\n"
        "    if _CFG['entrypoint']:\n"
        "        os.environ.update(env)\n"
        "        return _run_entrypoint(\n"
        "            str(_CFG['entrypoint']), repo_dir, args.data, args.out, args.seed\n"
        "        )\n"
        "    if _CFG['command']:\n"
        "        subst = {\n"
        "            '{data}': args.data,\n"
        "            '{out}': args.out,\n"
        "            '{seed}': str(args.seed),\n"
        "            '{repo}': str(repo_dir),\n"
        "        }\n"
        "        cmd = []\n"
        "        for idx, tok in enumerate(_CFG['command']):\n"
        "            val = str(tok)\n"
        "            for placeholder, repl in subst.items():\n"
        "                val = val.replace(placeholder, repl)\n"
        "            if idx == 0 and val in {'python', 'python3'}:\n"
        "                val = sys.executable\n"
        "            elif idx == 0 and (repo_dir / val).is_file():\n"
        "                val = str(repo_dir / val)\n"
        "            cmd.append(val)\n"
        "        cmd.extend(extra)\n"
        "    else:\n"
        "        script_p = repo_dir / str(_CFG['script'])\n"
        "        cmd = [\n"
        "            sys.executable, '-I', str(script_p),\n"
        "            '--data', args.data, '--out', args.out, '--seed', str(args.seed),\n"
        "            *extra,\n"
        "        ]\n"
        "    proc = subprocess.run(\n"
        "        cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, check=False\n"
        "    )\n"
        "    if proc.returncode != 0:\n"
        "        if proc.stdout:\n"
        "            sys.stdout.write(proc.stdout)\n"
        "        if proc.stderr:\n"
        "            sys.stderr.write(proc.stderr)\n"
        "        return int(proc.returncode)\n"
        "    out_p = Path(args.out)\n"
        "    if not out_p.is_file() or not out_p.read_text(encoding='utf-8').strip():\n"
        "        parsed = _parse_last_json_dict(proc.stdout)\n"
        "        if parsed is None:\n"
        "            sys.stderr.write(\n"
        "                'BlindTrial adapter: command exited 0 but neither wrote --out '\n"
        "                'nor printed a JSON object line to stdout.\\n'\n"
        "            )\n"
        "            return 1\n"
        "        out_p.parent.mkdir(parents=True, exist_ok=True)\n"
        "        out_p.write_text(json.dumps(parsed, allow_nan=False) + '\\n', encoding='utf-8')\n"
        "    return 0\n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )


def _ignore_copy(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if n in _SKIP_COPY_NAMES}


def prepare_staged_target(
    repo_dir: Path,
    target: TargetSpec,
    staging_root: Path,
) -> tuple[Path, str, str]:
    """Return `(effective_repo_dir, script_relpath, data_relpath)` for isolated execution.

    When `target.needs_adapter` is False (a standard `--data/--out/--seed` Python script
    with no extra env overrides), returns the repository directly without copying.
    Otherwise stages a clean copy into `staging_root` with `_blindtrial_adapter.py`
    so the user's real working tree is never modified.
    """
    if not target.needs_adapter and target.script is not None:
        return repo_dir, target.script, target.data
    staged_repo = staging_root / "repo"
    shutil.copytree(repo_dir, staged_repo, ignore=_ignore_copy, symlinks=False)
    adapter_path = staged_repo / ADAPTER_FILENAME
    adapter_path.write_text(build_adapter_source(target), encoding="utf-8")
    return staged_repo, ADAPTER_FILENAME, target.data
