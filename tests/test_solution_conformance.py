#!/usr/bin/env python3
"""Unit tests for scripts/check-solution-conformance.py."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "check-solution-conformance.py"
VERSION_SCRIPT_SRC = REPO_ROOT / "scripts" / "check-manifest-versions.sh"


def _load_conformance_module():
    spec = importlib.util.spec_from_file_location("check_solution_conformance", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


conformance = _load_conformance_module()


def _write_file(path: Path, content: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    os.chmod(path, 0o755 if executable else 0o644)


def _create_valid_repo(root: Path, app_id: str = "demo-app", version: str = "1.0.0") -> Path:
    scripts_dir = root / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    dst_ver = scripts_dir / "check-manifest-versions.sh"
    shutil.copy2(VERSION_SCRIPT_SRC, dst_ver)
    os.chmod(dst_ver, 0o755)

    sol = root / "solutions" / app_id
    _write_file(
        sol / "CMakeLists.txt",
        f"cmake_minimum_required(VERSION 3.5)\nproject({app_id} VERSION {version} LANGUAGES C CXX)\n",
    )
    _write_file(
        sol / "main" / "CMakeLists.txt",
        "component_register(COMPONENT_NAME main SRCS main.cpp REQUIREDS app_framework)\n",
    )
    _write_file(sol / "control" / "postinst", "#!/bin/sh\nexit 0\n", executable=True)
    _write_file(sol / "control" / "prerm", "#!/bin/sh\nexit 0\n", executable=True)
    _write_file(
        sol / "rootfs" / "etc" / "init.d" / f"K92{app_id}",
        "#!/bin/sh\nexit 0\n",
        executable=True,
    )
    manifest = {
        "id": app_id,
        "name": "Demo App",
        "type": "native",
        "init_script": f"/etc/init.d/K92{app_id}",
        "version": version,
        "models": [],
        "privacy_blur": False,
    }
    _write_file(
        sol / "rootfs" / "usr" / "share" / app_id / f"{app_id}.json",
        json.dumps(manifest, indent=2) + "\n",
    )
    return sol


class TestSolutionConformance(unittest.TestCase):
    def test_real_repository_passes_cli(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertIn("EXEMPT [legacy-no-manifest] solutions/detection-blur", proc.stdout)
        self.assertIn("OK:", proc.stdout)

    def test_valid_synthetic_repo_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_valid_repo(root)
            res = conformance.check_repo(
                root,
                legacy_no_manifest={},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertTrue(res.ok, msg=res.errors)
            self.assertEqual(res.solutions_checked, 1)
            self.assertEqual(res.manifests_checked, 1)

    def test_non_executable_control_script_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sol = _create_valid_repo(root)
            os.chmod(sol / "control" / "postinst", 0o644)
            res = conformance.check_repo(
                root,
                legacy_no_manifest={},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertFalse(res.ok)
            self.assertTrue(any("control/postinst" in e and "executable" in e for e in res.errors))

    def test_non_executable_init_script_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sol = _create_valid_repo(root)
            os.chmod(sol / "rootfs" / "etc" / "init.d" / "K92demo-app", 0o644)
            res = conformance.check_repo(
                root,
                legacy_no_manifest={},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertFalse(res.ok)
            self.assertTrue(any("K92demo-app" in e and "executable" in e for e in res.errors))

    def test_invalid_manifest_json_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sol = _create_valid_repo(root)
            _write_file(sol / "rootfs" / "usr" / "share" / "demo-app" / "demo-app.json", "{bad json")
            res = conformance.check_repo(
                root,
                run_version_check=False,
                legacy_no_manifest={},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertFalse(res.ok)
            self.assertTrue(any("invalid JSON" in e for e in res.errors))

    def test_misnamed_manifest_json_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sol = _create_valid_repo(root)
            own = sol / "rootfs" / "usr" / "share" / "demo-app" / "demo-app.json"
            misnamed = sol / "rootfs" / "usr" / "share" / "demo-app" / "manifest.json"
            own.rename(misnamed)
            res = conformance.check_repo(
                root,
                run_version_check=False,
                legacy_no_manifest={},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertFalse(res.ok)
            self.assertTrue(any("filename must match id 'demo-app'" in e for e in res.errors))
            self.assertTrue(any("missing manifest" in e for e in res.errors))

    def test_manifest_wrong_init_script_and_bad_id_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sol = _create_valid_repo(root)
            bad_manifest = {
                "id": "Demo_App",
                "name": "Demo App",
                "type": "native",
                "init_script": "/etc/init.d/S92demo-app",
                "version": "1.0.0",
            }
            _write_file(
                sol / "rootfs" / "usr" / "share" / "demo-app" / "demo-app.json",
                json.dumps(bad_manifest),
            )
            res = conformance.check_repo(
                root,
                run_version_check=False,
                legacy_no_manifest={},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertFalse(res.ok)
            self.assertTrue(any("invalid or missing 'id'" in e for e in res.errors))

            bad_manifest["id"] = "demo-app"
            _write_file(
                sol / "rootfs" / "usr" / "share" / "demo-app" / "demo-app.json",
                json.dumps(bad_manifest),
            )
            res2 = conformance.check_repo(
                root,
                run_version_check=False,
                legacy_no_manifest={},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertFalse(res2.ok)
            self.assertTrue(any("must be '/etc/init.d/K92demo-app'" in e for e in res2.errors))

    def test_version_drift_caught_via_shell_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sol = _create_valid_repo(root, version="1.2.0")
            mpath = sol / "rootfs" / "usr" / "share" / "demo-app" / "demo-app.json"
            data = json.loads(mpath.read_text(encoding="utf-8"))
            data["version"] = "1.1.0"
            _write_file(mpath, json.dumps(data, indent=2) + "\n")
            res = conformance.check_repo(
                root,
                run_version_check=True,
                legacy_no_manifest={},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertFalse(res.ok)
            self.assertTrue(any("check-manifest-versions.sh failed" in e for e in res.errors))

    def test_explicit_whitelist_and_stale_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sol = _create_valid_repo(root, app_id="legacy-app")
            (sol / "rootfs" / "usr" / "share" / "legacy-app" / "legacy-app.json").unlink()

            # Without whitelist, missing manifest fails.
            res_fail = conformance.check_repo(
                root,
                run_version_check=False,
                legacy_no_manifest={},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertFalse(res_fail.ok)

            # With explicit whitelist, passes and reports exemption explicitly.
            res_ok = conformance.check_repo(
                root,
                run_version_check=False,
                legacy_no_manifest={"legacy-app": "Documented test legacy app"},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertTrue(res_ok.ok, msg=res_ok.errors)
            self.assertTrue(
                any("EXEMPT [legacy-no-manifest] solutions/legacy-app" in x for x in res_ok.exemptions)
            )

            # Stale whitelist entry for non-existent solution fails.
            res_stale = conformance.check_repo(
                root,
                run_version_check=False,
                legacy_no_manifest={
                    "legacy-app": "Documented test legacy app",
                    "ghost-app": "Does not exist",
                },
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={},
            )
            self.assertFalse(res_stale.ok)
            self.assertTrue(any("Stale LEGACY_NO_MANIFEST_SOLUTIONS entry 'ghost-app'" in e for e in res_stale.errors))

    def test_invalid_supervisor_builtin_manifest_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_valid_repo(root)
            builtin = (
                root
                / "solutions"
                / "supervisor"
                / "rootfs"
                / "usr"
                / "share"
                / "supervisor"
                / "apps"
                / "broken.json"
            )
            _write_file(builtin, json.dumps({"id": "wrong-id", "name": "Broken", "type": "native", "version": "1.0.0", "init_script": "/etc/init.d/K92wrong-id"}))
            res = conformance.check_repo(
                root,
                run_version_check=False,
                legacy_no_manifest={},
                non_manifest_json={},
                non_manifest_json_dirs={},
                system_daemons={"supervisor": "system"},
            )
            self.assertFalse(res.ok)
            self.assertTrue(any("filename must match id 'wrong-id'" in e for e in res.errors))


if __name__ == "__main__":
    unittest.main()
