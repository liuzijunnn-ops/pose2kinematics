"""Download selected CMU locomotion trials and load them as trajectories."""

from __future__ import annotations

import hashlib
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from pose2kinematics.asf_amc import load_asf_amc
from pose2kinematics.constants import CMU_BASE_URL, TRIALS, TrialSpec
from pose2kinematics.synthetic import generate_synthetic_walk, read_synthetic_csv

USER_AGENT = (
    "pose2kinematics/0.1.1 (research; +https://github.com/liuzijunnn-ops/pose2kinematics)"
)


def default_data_dir() -> Path:
    env = os.environ.get("P2K_DATA") or os.environ.get("POSE2KINEMATICS_DATA")
    if env:
        return Path(env)
    return Path.cwd() / "data" / "raw"


def default_example_path() -> Path:
    """Locate the bundled synthetic walk after an editable or in-tree install."""
    relative = Path("data") / "examples" / "synthetic_walk.csv"
    candidates = [
        Path(__file__).resolve().parents[2] / relative,
        Path.cwd() / relative,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def trial_paths(data_dir: Path, spec: TrialSpec) -> tuple[Path, Path]:
    subj = data_dir / f"{spec.subject:02d}"
    return subj / spec.asf_name, subj / spec.amc_name


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_context() -> ssl.SSLContext:
    return ssl.create_default_context()


def _download(url: str, dest: Path, expected_sha256: str) -> None:
    """Fetch ``url`` into ``dest`` and require the published SHA-256 digest.

    ``mocap.cs.cmu.edu`` currently presents a Let's Encrypt YE2 leaf
    certificate without a stapled intermediate, which some CA bundles
    cannot verify. If the default SSL context fails, the bytes are
    fetched once more and accepted only when the digest matches.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    contexts: list[ssl.SSLContext | None] = [_verified_context(), None]
    for context in contexts:
        for attempt in range(3):
            try:
                if context is None:
                    context_use = ssl._create_unverified_context()
                else:
                    context_use = context
                with urllib.request.urlopen(request, context=context_use, timeout=60) as response:
                    data = response.read()
                if not data:
                    raise RuntimeError(f"Empty response from {url}")
                tmp.write_bytes(data)
                digest = hashlib.sha256(data).hexdigest()
                if digest != expected_sha256:
                    tmp.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {digest}"
                    )
                tmp.replace(dest)
                return
            except ssl.SSLError as exc:
                last_error = exc
                break  # try the next SSL context
            except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}") from last_error


def download_dataset(data_dir: Path | None = None, *, force: bool = False) -> Path:
    """Download the selected CMU walking and running trials into ``data_dir``."""
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    seen_asf: set[int] = set()
    for spec in TRIALS:
        asf_path, amc_path = trial_paths(data_dir, spec)
        ss = f"{spec.subject:02d}"
        if spec.subject not in seen_asf:
            url = f"{CMU_BASE_URL}/{ss}/{spec.asf_name}"
            if force or not asf_path.is_file() or sha256_file(asf_path) != spec.asf_sha256:
                _download(url, asf_path, spec.asf_sha256)
            seen_asf.add(spec.subject)
        url = f"{CMU_BASE_URL}/{ss}/{spec.amc_name}"
        if force or not amc_path.is_file() or sha256_file(amc_path) != spec.amc_sha256:
            _download(url, amc_path, spec.amc_sha256)
    return data_dir


@dataclass
class Trial:
    """One loaded locomotion trial in the canonical metre / second frame."""

    spec: TrialSpec
    positions: dict  # landmark -> (T, 3) metres, X anterior, Y left, Z up

    @property
    def fs(self) -> float:
        return self.spec.fs

    @property
    def n_samples(self) -> int:
        return int(self.positions["pelvis"].shape[0])

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs

    @property
    def trial_id(self) -> str:
        return self.spec.trial_id


def load_trial(data_dir: Path, spec: TrialSpec) -> Trial:
    asf_path, amc_path = trial_paths(data_dir, spec)
    if not asf_path.is_file() or not amc_path.is_file():
        raise FileNotFoundError(
            f"Missing {spec.trial_id} in {data_dir}. Run: p2k download"
        )
    if sha256_file(asf_path) != spec.asf_sha256:
        raise ValueError(f"SHA-256 mismatch for {asf_path}")
    if sha256_file(amc_path) != spec.amc_sha256:
        raise ValueError(f"SHA-256 mismatch for {amc_path}")
    positions = load_asf_amc(asf_path, amc_path, canonicalize=True)
    return Trial(spec=spec, positions=positions)


def iter_trials(data_dir: Path) -> list[Trial]:
    return [load_trial(data_dir, spec) for spec in TRIALS]


def load_example(path: Path | None = None) -> tuple[dict, float]:
    """Load the bundled synthetic walking CSV, or generate it if the file is absent."""
    if path is not None:
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Example file not found: {resolved}")
        return read_synthetic_csv(resolved)
    resolved = default_example_path()
    if resolved.is_file():
        return read_synthetic_csv(resolved)
    positions, truth = generate_synthetic_walk()
    return positions, truth.fs
