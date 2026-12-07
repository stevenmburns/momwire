"""The signing-only rehearsal (momwire#2118) is the real path, and never a release.

``.github/workflows/sign-rehearsal.yml`` re-signs main's self-signed Windows
bundles with the real certificate. It is worth running only while it signs
the way a tag does, and it is safe to run only while nothing in it can reach
a release. Both halves are structural, so both are held here:

* its identity steps are eznec-dropin.yml's azure-mode steps, and those are
  standalone.yml's (windows-nopython, windows-single): one copy drifting
  would make the rehearsal prove a path no tag takes;
* it signs through ``standalone/sign_windows.py`` (sign.py's ``sign()``) and
  never sets the chain waiver, so "chain verified" is a hard gate;
* workflow_dispatch is its only trigger, its token cannot write, and it
  neither attaches nor publishes; what it uploads is named -SIGNTEST.
"""

from __future__ import annotations

import pathlib
import re

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOWS = pathlib.Path(__file__).resolve().parent.parent / ".github" / "workflows"
REHEARSAL = "sign-rehearsal.yml"

# The azure-mode identity steps, by name, as every signing job spells them.
IDENTITY_STEPS = (
    ".NET 8 runtime (the runner's, else Microsoft's current host)",
    "Install the Artifact Signing dlib (azure mode)",
    "Write the Artifact Signing metadata (azure mode)",
)
SIGNING_JOBS = (
    ("eznec-dropin.yml", "freeze"),
    ("standalone.yml", "windows-nopython"),
    ("standalone.yml", "windows-single"),
    (REHEARSAL, "sign"),
)


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _on(spec: dict) -> dict:
    on = spec.get("on", spec.get(True))  # YAML 1.1 reads `on` as True
    return {on: None} if isinstance(on, str) else dict(on or {})


def _without_comments(step: dict) -> dict:
    """The step with its script's whole-line comments dropped: the copies
    may explain themselves differently, they may not differ in what runs."""
    out = dict(step)
    if "run" in out:
        lines = [
            ln for ln in out["run"].splitlines() if not ln.lstrip().startswith("#")
        ]
        out["run"] = "\n".join(lines)
    return out


def _steps(name: str, job: str) -> list[dict]:
    return _load(name)["jobs"][job]["steps"]


@pytest.mark.parametrize("step_name", IDENTITY_STEPS)
def test_every_signing_job_runs_the_same_identity_step(step_name):
    found = {}
    for wf, job in SIGNING_JOBS:
        hits = [s for s in _steps(wf, job) if s.get("name") == step_name]
        assert len(hits) == 1, (wf, job, step_name, len(hits))
        found[(wf, job)] = _without_comments(hits[0])
    reference = found[SIGNING_JOBS[0]]
    for key, step in found.items():
        assert step == reference, (
            f"{key} has drifted from eznec-dropin.yml's {step_name!r}"
        )


def test_the_rehearsal_is_dispatch_only():
    assert set(_on(_load(REHEARSAL))) == {"workflow_dispatch"}


def test_the_rehearsal_cannot_write_or_release():
    spec = _load(REHEARSAL)
    assert spec["permissions"] == {"contents": "read", "actions": "read"}
    for jid, job in spec["jobs"].items():
        assert "permissions" not in job, jid  # nothing widens the token
    text = (WORKFLOWS / REHEARSAL).read_text(encoding="utf-8")
    for forbidden in (
        "action-gh-release",
        "gh-action-pypi-publish",
        "gh release",
        "twine",
    ):
        assert forbidden not in text, forbidden


def test_the_rehearsal_signs_with_the_real_certificate_and_no_waiver():
    spec = _load(REHEARSAL)
    job = spec["jobs"]["sign"]
    assert job["env"]["MOMWIRE_SIGN_MODE"] == "azure"
    for step in job["steps"]:
        assert "MOMWIRE_SIGN_ALLOW_UNTRUSTED" not in str(step), step.get("name")
        assert "New-SelfSignedCertificate" not in str(step), step.get("name")
    signing = [s for s in job["steps"] if "sign_windows.py" in s.get("run", "")]
    assert len(signing) == 1
    env = signing[0]["env"]
    for var in ("AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET"):
        assert env[var] == "${{ secrets.%s }}" % var
    # The secrets ride on the signing step only.
    others = [s for s in job["steps"] if s is not signing[0]]
    assert not any("secrets." in str(s) for s in others)


def test_what_the_rehearsal_uploads_is_named_signtest():
    job = _load(REHEARSAL)["jobs"]["sign"]
    uploads = [s for s in job["steps"] if "upload-artifact" in s.get("uses", "")]
    assert uploads
    for u in uploads:
        assert u["with"]["name"].endswith("-SIGNTEST")
        assert u["with"]["path"].endswith("-SIGNTEST.zip")
        assert int(u["with"]["retention-days"]) <= 7


def test_the_rehearsal_reads_the_bundles_the_builds_name():
    """The artifact names it downloads are the SELFSIGNED-rehearsal names
    eznec-dropin.yml and standalone.yml compute from their stems."""
    text = (WORKFLOWS / REHEARSAL).read_text(encoding="utf-8")
    wanted = set(re.findall(r"-n (\S+-SELFSIGNED-rehearsal)\b", text))
    assert wanted == {
        "momwire-windows-SELFSIGNED-rehearsal",
        "momwire-nec5-windows-x64-SELFSIGNED-rehearsal",
        "momwire-nec5-windows-x64-single-SELFSIGNED-rehearsal",
    }
    stems = {
        "eznec-dropin.yml": {"momwire-windows"},
        "standalone.yml": {
            "momwire-nec5-windows-x64",
            "momwire-nec5-windows-x64-single",
        },
    }
    for wf, names in stems.items():
        src = (WORKFLOWS / wf).read_text(encoding="utf-8")
        assert '"$stem-SELFSIGNED-rehearsal"' in src, wf
        for stem in names:
            assert f"'{stem}'" in src, (wf, stem)
