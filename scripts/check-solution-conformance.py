#!/usr/bin/env python3
"""Executable conformance checks for solutions/* and gallery manifests.

Checks enforced (matching .claude/skills/recamera-app/SKILL.md and
solutions/supervisor/main/src/api_app.cpp):
  1. Manifest version sync via scripts/check-manifest-versions.sh.
  2. Executable permissions (+x) and valid names on solutions/*/control/*.
  3. Executable permissions (+x) and safe names on solutions/*/rootfs/etc/init.d/*.
  4. Valid JSON, naming (<id>.json, not manifest.json), and schema constraints
     for gallery manifests under solutions/*/rootfs/usr/share/ and
     solutions/supervisor/rootfs/usr/share/supervisor/apps/.
  5. Gallery app completeness (K92<id> init script, control/postinst + prerm,
     <id>.json manifest) for app_framework / K* solutions, with explicit,
     non-silent whitelisting for documented historical exceptions.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

VALID_CONTROL_SCRIPTS = frozenset({"preinst", "postinst", "prerm", "postrm"})
VALID_MANIFEST_TYPES = frozenset({"native", "external-firmware"})

APP_ID_RE = re.compile(r"^[a-z0-9-]{1,64}$")
INIT_BASENAME_RE = re.compile(r"^[SK][0-9][A-Za-z0-9._-]{0,62}$")
APP_FRAMEWORK_RE = re.compile(r"\bapp_framework\b")

# Documented system daemons that use S* init scripts instead of K92 gallery hooks.
SYSTEM_DAEMON_SOLUTIONS: Dict[str, str] = {
    "brcm-patchram-plus": "System Bluetooth firmware loader (S41bt-init), not a gallery app",
    "sscma-node": "System Node-RED backend service (S91sscma-node), not a gallery app",
    "supervisor": "Device management HTTP/Web UI service (S93sscma-supervisor), not a gallery app",
}

# Documented non-manifest JSON files/directories under solutions/<id>/rootfs/usr/share/.
# Every listed file (or *.json inside a listed directory) is still parsed as valid JSON.
EXPLICIT_NON_MANIFEST_JSON: Dict[Tuple[str, str], str] = {
    ("supervisor", "supervisor/flows.json"): "Default Node-RED flow template shipped by supervisor",
    ("supervisor", "supervisor/flows_gimbal.json"): "Gimbal Node-RED flow template shipped by supervisor",
}
EXPLICIT_NON_MANIFEST_JSON_DIRS: Dict[Tuple[str, str], str] = {
    ("supervisor", "supervisor/models"): "Preinstalled model metadata JSONs shipped by supervisor",
}

# Explicit historical exceptions (never silently skipped; stale entries fail the check).
LEGACY_NO_MANIFEST_SOLUTIONS: Dict[str, str] = {
    "detection-blur": (
        "Legacy non-app_framework solution with K92detection-blur and no gallery manifest"
    ),
}


@dataclass
class CheckResult:
    errors: List[str] = field(default_factory=list)
    exemptions: List[str] = field(default_factory=list)
    solutions_checked: int = 0
    manifests_checked: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def _is_executable(path: Path) -> bool:
    return bool(os.stat(path).st_mode & stat.S_IXUSR)


def _uses_app_framework(sol_dir: Path) -> bool:
    for rel in ("CMakeLists.txt", "main/CMakeLists.txt"):
        cmake = sol_dir / rel
        if cmake.is_file():
            text = cmake.read_text(encoding="utf-8", errors="replace")
            if APP_FRAMEWORK_RE.search(text):
                return True
    return False


def _validate_manifest_file(
    manifest_path: Path,
    repo_root: Path,
    expected_id: Optional[str],
    sol_dir: Optional[Path],
    errors: List[str],
) -> None:
    rel = manifest_path.relative_to(repo_root)
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{rel}: invalid JSON: {exc}")
        return

    if not isinstance(data, dict):
        errors.append(f"{rel}: manifest root must be a JSON object")
        return

    app_id = data.get("id")
    if not isinstance(app_id, str) or not APP_ID_RE.match(app_id):
        errors.append(f"{rel}: invalid or missing 'id' ({app_id!r}; expected [a-z0-9-]{{1,64}})")
    else:
        if manifest_path.stem != app_id:
            errors.append(
                f"{rel}: filename must match id '{app_id}' (expected '{app_id}.json')"
            )
        if expected_id is not None and app_id != expected_id:
            errors.append(
                f"{rel}: manifest id '{app_id}' does not match solution directory '{expected_id}'"
            )

    app_type = data.get("type")
    if not isinstance(app_type, str) or app_type not in VALID_MANIFEST_TYPES:
        errors.append(
            f"{rel}: invalid 'type' ({app_type!r}; expected one of {sorted(VALID_MANIFEST_TYPES)})"
        )

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append(f"{rel}: missing or empty 'name'")

    version = data.get("version")
    if not isinstance(version, str) or not version.strip():
        errors.append(f"{rel}: missing or empty 'version'")

    init_script = data.get("init_script")
    if not isinstance(init_script, str) or not init_script.startswith("/etc/init.d/"):
        errors.append(f"{rel}: 'init_script' must start with '/etc/init.d/' (got {init_script!r})")
    else:
        base = init_script[len("/etc/init.d/") :]
        if "/" in base or not INIT_BASENAME_RE.match(base):
            errors.append(f"{rel}: invalid 'init_script' basename {base!r}")
        elif app_type == "native" and isinstance(app_id, str) and APP_ID_RE.match(app_id):
            expected_init = f"/etc/init.d/K92{app_id}"
            if init_script != expected_init:
                errors.append(
                    f"{rel}: native app 'init_script' must be '{expected_init}' (got {init_script!r})"
                )
            if sol_dir is not None:
                init_file = sol_dir / "rootfs" / init_script.lstrip("/")
                if not init_file.is_file():
                    errors.append(
                        f"{rel}: referenced init_script missing at {init_file.relative_to(repo_root)}"
                    )

    for list_field in ("models", "pipeline"):
        if list_field in data and not isinstance(data[list_field], list):
            errors.append(f"{rel}: '{list_field}' must be a JSON array")

    if "requires" in data:
        req = data["requires"]
        if not isinstance(req, list) or not all(isinstance(item, str) for item in req):
            errors.append(f"{rel}: 'requires' must be an array of strings")

    if "privacy_blur" in data and not isinstance(data["privacy_blur"], bool):
        errors.append(f"{rel}: 'privacy_blur' must be a boolean")


def check_repo(
    repo_root: Path,
    *,
    run_version_check: bool = True,
    legacy_no_manifest: Optional[Dict[str, str]] = None,
    non_manifest_json: Optional[Dict[Tuple[str, str], str]] = None,
    non_manifest_json_dirs: Optional[Dict[Tuple[str, str], str]] = None,
    system_daemons: Optional[Dict[str, str]] = None,
) -> CheckResult:
    repo_root = repo_root.resolve()
    result = CheckResult()

    wl_no_manifest = (
        LEGACY_NO_MANIFEST_SOLUTIONS if legacy_no_manifest is None else legacy_no_manifest
    )
    wl_non_manifest = (
        EXPLICIT_NON_MANIFEST_JSON if non_manifest_json is None else non_manifest_json
    )
    wl_non_manifest_dirs = (
        EXPLICIT_NON_MANIFEST_JSON_DIRS
        if non_manifest_json_dirs is None
        else non_manifest_json_dirs
    )
    wl_system = SYSTEM_DAEMON_SOLUTIONS if system_daemons is None else system_daemons

    # 1. Run scripts/check-manifest-versions.sh
    if run_version_check:
        version_script = repo_root / "scripts" / "check-manifest-versions.sh"
        if not version_script.is_file():
            result.errors.append(f"Missing version check script: {version_script}")
        else:
            proc = subprocess.run(
                ["bash", str(version_script)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                detail = (proc.stdout + "\n" + proc.stderr).strip()
                result.errors.append(
                    f"scripts/check-manifest-versions.sh failed (exit {proc.returncode}):\n{detail}"
                )

    solutions_dir = repo_root / "solutions"
    if not solutions_dir.is_dir():
        result.errors.append(f"Missing solutions directory: {solutions_dir}")
        return result

    solution_dirs = sorted(p for p in solutions_dir.iterdir() if p.is_dir())
    solution_names = {p.name for p in solution_dirs}

    # Fail if any whitelisted solution directory no longer exists.
    for wl_sol in sorted(wl_no_manifest):
        if wl_sol not in solution_names:
            result.errors.append(
                f"Stale LEGACY_NO_MANIFEST_SOLUTIONS entry '{wl_sol}': directory solutions/{wl_sol} does not exist"
            )

    seen_non_manifest: set[Tuple[str, str]] = set()
    seen_non_manifest_dirs: set[Tuple[str, str]] = set()

    # 2. Validate every solution under solutions/*
    for sol_dir in solution_dirs:
        sol_id = sol_dir.name
        result.solutions_checked += 1

        # 2a. control/* executable permissions and valid names
        control_dir = sol_dir / "control"
        if control_dir.is_dir():
            for entry in sorted(control_dir.iterdir()):
                if not entry.is_file():
                    continue
                rel = entry.relative_to(repo_root)
                if entry.name not in VALID_CONTROL_SCRIPTS:
                    result.errors.append(
                        f"{rel}: unexpected control script name (expected one of {sorted(VALID_CONTROL_SCRIPTS)})"
                    )
                if not _is_executable(entry):
                    result.errors.append(
                        f"{rel}: control script is not executable (run chmod +x)"
                    )

        # 2b. rootfs/etc/init.d/* executable permissions and safe names
        init_dir = sol_dir / "rootfs" / "etc" / "init.d"
        init_files: List[Path] = []
        if init_dir.is_dir():
            for entry in sorted(init_dir.iterdir()):
                if not entry.is_file():
                    continue
                init_files.append(entry)
                rel = entry.relative_to(repo_root)
                if not _is_executable(entry):
                    result.errors.append(
                        f"{rel}: init script is not executable (run chmod +x)"
                    )
                if not INIT_BASENAME_RE.match(entry.name):
                    result.errors.append(
                        f"{rel}: invalid init script name (expected [SK][0-9][A-Za-z0-9._-]+)"
                    )

        # 2c. Manifest JSON files under rootfs/usr/share/
        share_dir = sol_dir / "rootfs" / "usr" / "share"
        manifest_files: List[Path] = []
        if share_dir.is_dir():
            for json_path in sorted(share_dir.rglob("*.json")):
                # Supervisor built-in gallery manifests are validated in Step 3.
                if (
                    sol_id == "supervisor"
                    and json_path.parent == share_dir / "supervisor" / "apps"
                ):
                    continue

                rel = json_path.relative_to(repo_root)
                share_rel = json_path.relative_to(share_dir).as_posix()
                share_parent_rel = json_path.parent.relative_to(share_dir).as_posix()
                file_key = (sol_id, share_rel)
                dir_key = (sol_id, share_parent_rel)
                if file_key in wl_non_manifest:
                    seen_non_manifest.add(file_key)
                    result.exemptions.append(
                        f"EXEMPT [non-manifest-json] {rel}: {wl_non_manifest[file_key]}"
                    )
                    try:
                        json.loads(json_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        result.errors.append(f"{rel}: invalid JSON: {exc}")
                    continue
                if dir_key in wl_non_manifest_dirs:
                    seen_non_manifest_dirs.add(dir_key)
                    result.exemptions.append(
                        f"EXEMPT [non-manifest-json-dir] {rel}: {wl_non_manifest_dirs[dir_key]}"
                    )
                    try:
                        json.loads(json_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        result.errors.append(f"{rel}: invalid JSON: {exc}")
                    continue

                manifest_files.append(json_path)
                result.manifests_checked += 1
                expected_dir = share_dir / sol_id
                if json_path.parent != expected_dir:
                    result.errors.append(
                        f"{rel}: manifest must live under solutions/{sol_id}/rootfs/usr/share/{sol_id}/{sol_id}.json"
                    )
                _validate_manifest_file(
                    json_path,
                    repo_root,
                    expected_id=sol_id,
                    sol_dir=sol_dir,
                    errors=result.errors,
                )

        # 2d. Gallery app completeness (app_framework / K* init / manifest present)
        if sol_id in wl_system:
            result.exemptions.append(
                f"EXEMPT [system-daemon] solutions/{sol_id}: {wl_system[sol_id]}"
            )
            continue

        uses_af = _uses_app_framework(sol_dir)
        has_k_init = any(f.name.startswith("K") for f in init_files)
        is_gallery_candidate = uses_af or has_k_init or bool(manifest_files)

        if is_gallery_candidate:
            expected_init = init_dir / f"K92{sol_id}"
            if not expected_init.is_file():
                result.errors.append(
                    f"solutions/{sol_id}: gallery app must provide rootfs/etc/init.d/K92{sol_id}"
                )

            for req_ctrl in ("postinst", "prerm"):
                ctrl_path = control_dir / req_ctrl
                if not ctrl_path.is_file():
                    result.errors.append(
                        f"solutions/{sol_id}: gallery app must provide control/{req_ctrl}"
                    )

            expected_manifest = share_dir / sol_id / f"{sol_id}.json"
            if sol_id in wl_no_manifest:
                if expected_manifest.is_file():
                    result.errors.append(
                        f"Stale LEGACY_NO_MANIFEST_SOLUTIONS entry '{sol_id}': "
                        f"{expected_manifest.relative_to(repo_root)} now exists; remove from whitelist"
                    )
                else:
                    result.exemptions.append(
                        f"EXEMPT [legacy-no-manifest] solutions/{sol_id}: {wl_no_manifest[sol_id]}"
                    )
            elif not expected_manifest.is_file():
                result.errors.append(
                    f"solutions/{sol_id}: gallery app missing manifest "
                    f"rootfs/usr/share/{sol_id}/{sol_id}.json"
                )
        elif sol_id in wl_no_manifest:
            result.errors.append(
                f"Stale LEGACY_NO_MANIFEST_SOLUTIONS entry '{sol_id}': not a gallery app candidate"
            )

    for key in sorted(wl_non_manifest):
        if key not in seen_non_manifest:
            sol_id, rel_path = key
            result.errors.append(
                f"Stale EXPLICIT_NON_MANIFEST_JSON entry {key}: "
                f"solutions/{sol_id}/rootfs/usr/share/{rel_path} not found"
            )

    for key in sorted(wl_non_manifest_dirs):
        if key not in seen_non_manifest_dirs:
            sol_id, rel_dir = key
            result.errors.append(
                f"Stale EXPLICIT_NON_MANIFEST_JSON_DIRS entry {key}: "
                f"no *.json found under solutions/{sol_id}/rootfs/usr/share/{rel_dir}"
            )

    # 3. Validate supervisor built-in gallery manifests
    builtin_dir = solutions_dir / "supervisor" / "rootfs" / "usr" / "share" / "supervisor" / "apps"
    if builtin_dir.is_dir():
        for entry in sorted(builtin_dir.iterdir()):
            if not entry.is_file():
                continue
            if entry.name.endswith(".json.example"):
                rel = entry.relative_to(repo_root)
                result.exemptions.append(
                    f"EXEMPT [example-template] {rel}: example manifest template"
                )
                continue
            if entry.suffix == ".json":
                result.manifests_checked += 1
                _validate_manifest_file(
                    entry,
                    repo_root,
                    expected_id=None,
                    sol_dir=None,
                    errors=result.errors,
                )

    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check solutions/* conformance and manifests.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: parent of scripts/)",
    )
    parser.add_argument(
        "--skip-version-check",
        action="store_true",
        help="Skip invoking scripts/check-manifest-versions.sh",
    )
    args = parser.parse_args(argv)

    res = check_repo(args.repo_root, run_version_check=not args.skip_version_check)

    for item in res.exemptions:
        print(item)

    if res.errors:
        print(f"\nFAIL: {len(res.errors)} conformance error(s) found:", file=sys.stderr)
        for err in res.errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"\nOK: {res.solutions_checked} solution(s) and {res.manifests_checked} manifest(s) "
        f"passed conformance checks ({len(res.exemptions)} explicit whitelist item(s))."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
