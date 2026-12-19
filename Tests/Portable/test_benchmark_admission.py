"""Exercise actual benchmark admission in pwsh; no timing or hardware claims."""

import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER = r"""
param([string]$Suite,[string]$OutputRoot,[string]$RunId)
if ($env:PCAI_FIXTURE_MODE -eq 'runner-failed') { exit 23 }
if ($env:PCAI_FIXTURE_MODE -eq 'no-report') { exit 0 }
$d=Join-Path $OutputRoot $RunId
New-Item -ItemType Directory -Path $d -Force|Out-Null
$rows=@(
 @{CaseId='one';Backend='native';MeanMs=10;MedianMs=10;Iterations=3},
 @{CaseId='two';Backend='native';MeanMs=10;MedianMs=10;Iterations=3}
)
$repo=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$configPath=Join-Path $repo 'Config/pcai-tooling-benchmarks.json'
$r=@{
 ConfigSha256=(Get-FileHash $configPath).Hash
 RunnerSha256=(Get-FileHash $PSCommandPath).Hash
 SchemaVersion=2
 RunId=$RunId
 GitHead=(& git -C $repo rev-parse HEAD).Trim()
 Suite=$Suite
 MeasurementsComplete=$true
 Machine=[Environment]::MachineName
 Architecture=[Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString()
 HostOS=[Runtime.InteropServices.RuntimeInformation]::OSDescription
 SelectedCases=@('one','two')
 Results=$rows
}
switch($env:PCAI_FIXTURE_MODE) {
 'stale-run' {$r.RunId='00000000000000000000000000000000'}
 'stale-head' {$r.GitHead='0000000000000000000000000000000000000000'}
 'bad-config' {$r.ConfigSha256='bad'}
 'bad-runner' {$r.RunnerSha256='bad'}
 'foreign-host' {$r.Machine='not-this-machine'}
 'missing-case' {$r.Results=@($rows[0])}
 'missing-backend' {$rows[0].Backend='fallback'}
 'empty' {$r.Results=@()}
 'invalid-number' {$rows[0].MeanMs=0}
 'failed-measurements' {$r.MeasurementsComplete=$false}
 'truthy-status' {$r.MeasurementsComplete='true'}
 'regression' {$rows[0].MeanMs=20}
 'duplicate' {$r.Results=@($rows[0],$rows[1],$rows[0])}
}
$r|ConvertTo-Json -Depth 8|Set-Content (Join-Path $d 'tooling-benchmark-report.json')
"""


def _gate_timeout_seconds() -> float:
    # Cold nested `pwsh -> Invoke-BenchmarkGate.ps1 -> pwsh -> git` exceeds 20 s
    # on contended 4-core containers (minisforum-ms01 PR #624/#626) and Windows
    # under load (dtm-p1gen9). Default 60 s leaves headroom without hiding hangs.
    raw = os.environ.get("PCAI_ADMISSION_GATE_TIMEOUT_SECONDS", "60")
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            "PCAI_ADMISSION_GATE_TIMEOUT_SECONDS must be a positive number, "
            f"got {raw!r}"
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            "PCAI_ADMISSION_GATE_TIMEOUT_SECONDS must be a finite positive number, "
            f"got {raw!r}"
        )
    return value


class AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._template_tmp = tempfile.TemporaryDirectory(prefix="pcai-admission-tpl-")
        cls.template_root = Path(cls._template_tmp.name)
        (cls.template_root / "Tests/Benchmarks").mkdir(parents=True)
        (cls.template_root / "Config").mkdir()
        gitdir = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--absolute-git-dir"], text=True
        ).strip()
        # Read-only metadata pointer, no checkout/source mutation in the real repo.
        (cls.template_root / ".git").write_text("gitdir: " + gitdir + "\n")
        shutil.copyfile(
            ROOT / "Tests/Invoke-BenchmarkGate.ps1",
            cls.template_root / "Tests/Invoke-BenchmarkGate.ps1",
        )
        (
            cls.template_root / "Tests/Benchmarks/Invoke-PcaiToolingBenchmarks.ps1"
        ).write_text(RUNNER)
        (cls.template_root / "Config/pcai-tooling-benchmarks.json").write_text(
            json.dumps({"suites": {"quick": ["one", "two"]}})
        )
        cls.template_baseline = cls.template_root / "baseline.json"
        # Save baseline once per test class to avoid repeating cold nested pwsh runs
        # in every test method.
        good = cls._run_gate_for(
            cls.template_root / "Tests/Invoke-BenchmarkGate.ps1",
            cls.template_baseline,
            "good",
            save=True,
        )
        if good.returncode != 0:
            cls._template_tmp.cleanup()
            raise AssertionError(good.stdout + good.stderr)

    @classmethod
    def tearDownClass(cls):
        cls._template_tmp.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pcai-admission-")
        self.root = Path(self.tmp.name) / "ws"
        shutil.copytree(self.template_root, self.root)
        self.gate = self.root / "Tests/Invoke-BenchmarkGate.ps1"
        self.baseline = self.root / "baseline.json"

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def _run_gate_for(gate: Path, baseline: Path, mode: str, save: bool = False):
        args = [
            "pwsh",
            "-NoLogo",
            "-NoProfile",
            "-File",
            str(gate),
            "-BaselinePath",
            str(baseline),
            "-FailOnRegression",
            "-Format",
            "Json",
        ]
        if save:
            args.append("-SaveBaseline")
        return subprocess.run(
            args,
            env={**os.environ, "PCAI_FIXTURE_MODE": mode},
            capture_output=True,
            text=True,
            timeout=_gate_timeout_seconds(),
            check=False,
        )

    def run_gate(self, mode, save=False):
        return self._run_gate_for(self.gate, self.baseline, mode, save=save)

    # Protects timeout config parsing; detects zero/negative/non-numeric overrides.
    def test_gate_timeout_env_validation(self):
        prev = os.environ.get("PCAI_ADMISSION_GATE_TIMEOUT_SECONDS")
        try:
            os.environ.pop("PCAI_ADMISSION_GATE_TIMEOUT_SECONDS", None)
            self.assertEqual(_gate_timeout_seconds(), 60.0)
            os.environ["PCAI_ADMISSION_GATE_TIMEOUT_SECONDS"] = "45.5"
            self.assertEqual(_gate_timeout_seconds(), 45.5)
            for bad in ("0", "-5", "abc", "nan", "inf"):
                with self.subTest(bad=bad):
                    os.environ["PCAI_ADMISSION_GATE_TIMEOUT_SECONDS"] = bad
                    with self.assertRaises(ValueError):
                        _gate_timeout_seconds()
        finally:
            if prev is None:
                os.environ.pop("PCAI_ADMISSION_GATE_TIMEOUT_SECONDS", None)
            else:
                os.environ["PCAI_ADMISSION_GATE_TIMEOUT_SECONDS"] = prev

    # Protects usable admission; detects rejecting valid fresh evidence or hiding
    # a real slowdown. Needs pwsh/git; breadcrumb: Tests/Invoke-BenchmarkGate.ps1.
    def test_fresh_compatible_evidence_passes_and_regression_fails(self):
        r = self.run_gate("good")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('"regression_count": 0', r.stdout)
        self.assertNotEqual(self.run_gate("regression").returncode, 0)

    # Protects fail-closed admission; detects stale reports, foreign identity,
    # missing measurements, backend fallback, invalid values and truthy status.
    # Needs synthetic runner only, no benchmark hardware; breadcrumb: same gate.
    def test_incomplete_or_incompatible_evidence_is_rejected(self):
        for mode in [
            "runner-failed",
            "no-report",
            "stale-run",
            "stale-head",
            "bad-config",
            "bad-runner",
            "foreign-host",
            "missing-case",
            "missing-backend",
            "empty",
            "invalid-number",
            "failed-measurements",
            "truthy-status",
            "duplicate",
        ]:
            with self.subTest(mode=mode):
                r = self.run_gate(mode)
                self.assertNotEqual(r.returncode, 0, mode + ": " + r.stdout + r.stderr)

    # Protects a missing baseline from certifying a build. Detects previous skip
    # exit0. Needs no runner; breadcrumb: baseline admission in the same gate.
    def test_missing_baseline_fails(self):
        self.baseline.unlink()
        self.assertNotEqual(self.run_gate("good").returncode, 0)


if __name__ == "__main__":
    unittest.main()
