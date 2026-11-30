"""Parse CMU ASF/AMC files and compute 3D joint positions by forward kinematics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pose2kinematics.constants import CMU_METERS_PER_RAW, LANDMARKS


def euler_xyz_matrices(rx: np.ndarray, ry: np.ndarray, rz: np.ndarray, *, degrees: bool = True) -> np.ndarray:
    """Stacked extrinsic XYZ rotation matrices, shape ``(N, 3, 3)``.

    ``R = Rz @ Ry @ Rx``, matching the static ``XYZ`` convention used by
    the Acclaim ASF axis specification (and by ``transforms3d`` ``sxyz``).
    """
    rx = np.asarray(rx, dtype=float)
    ry = np.asarray(ry, dtype=float)
    rz = np.asarray(rz, dtype=float)
    if degrees:
        rx = np.deg2rad(rx)
        ry = np.deg2rad(ry)
        rz = np.deg2rad(rz)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    n = rx.shape[0]
    rx_m = np.zeros((n, 3, 3))
    ry_m = np.zeros((n, 3, 3))
    rz_m = np.zeros((n, 3, 3))
    rx_m[:, 0, 0] = 1.0
    rx_m[:, 1, 1] = cx
    rx_m[:, 1, 2] = -sx
    rx_m[:, 2, 1] = sx
    rx_m[:, 2, 2] = cx
    ry_m[:, 0, 0] = cy
    ry_m[:, 0, 2] = sy
    ry_m[:, 1, 1] = 1.0
    ry_m[:, 2, 0] = -sy
    ry_m[:, 2, 2] = cy
    rz_m[:, 0, 0] = cz
    rz_m[:, 0, 1] = -sz
    rz_m[:, 1, 0] = sz
    rz_m[:, 1, 1] = cz
    rz_m[:, 2, 2] = 1.0
    return rz_m @ ry_m @ rx_m


def euler_xyz_matrix(rx: float, ry: float, rz: float, *, degrees: bool = True) -> np.ndarray:
    """Single 3×3 extrinsic XYZ rotation."""
    return euler_xyz_matrices(
        np.array([rx], dtype=float),
        np.array([ry], dtype=float),
        np.array([rz], dtype=float),
        degrees=degrees,
    )[0]


@dataclass
class Bone:
    name: str
    direction: np.ndarray
    length: float
    axis: np.ndarray
    dof: list[str] = field(default_factory=list)
    parent: str | None = None
    children: list[str] = field(default_factory=list)
    axis_order: str = "XYZ"

    @property
    def C(self) -> np.ndarray:
        return euler_xyz_matrix(*self.axis)


@dataclass
class Skeleton:
    """A parsed ASF skeleton with bone lengths already converted to metres."""

    bones: dict[str, Bone]
    root_order: tuple[str, ...]
    scale: float

    def topological_order(self) -> list[str]:
        order: list[str] = []
        queue = ["root"]
        while queue:
            name = queue.pop(0)
            if name != "root":
                order.append(name)
            queue.extend(self.bones[name].children if name in self.bones else [])
        # root is not in bones; children of root are stored on a synthetic entry
        return order


def _strip_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def parse_asf(path: Path | str, *, scale: float = CMU_METERS_PER_RAW) -> Skeleton:
    """Parse an Acclaim skeleton file.

    Bone lengths are multiplied by ``scale`` (the CMU-to-metres factor by
    default). The ``:units length`` field is *not* applied on top of that
    factor; see :data:`CMU_METERS_PER_RAW`.
    """
    path = Path(path)
    lines = _strip_lines(path)
    root_order = ["TX", "TY", "TZ", "RX", "RY", "RZ"]
    bones: dict[str, Bone] = {}
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i].strip()
        if raw.startswith(":root"):
            i += 1
            while i < n and not lines[i].strip().startswith(":"):
                parts = lines[i].split()
                if parts and parts[0].lower() == "order":
                    root_order = [p.upper() for p in parts[1:]]
                i += 1
            continue
        if raw.startswith(":bonedata"):
            i += 1
            while i < n and not lines[i].strip().startswith(":"):
                if lines[i].strip() != "begin":
                    i += 1
                    continue
                fields: dict[str, object] = {
                    "name": None,
                    "direction": np.zeros(3),
                    "length": 0.0,
                    "axis": np.zeros(3),
                    "dof": [],
                    "axis_order": "XYZ",
                }
                i += 1
                while i < n and lines[i].strip() != "end":
                    parts = lines[i].split()
                    if not parts:
                        i += 1
                        continue
                    key = parts[0].lower()
                    if key == "name":
                        fields["name"] = parts[1]
                    elif key == "direction":
                        fields["direction"] = np.array([float(x) for x in parts[1:4]], dtype=float)
                    elif key == "length":
                        fields["length"] = float(parts[1]) * scale
                    elif key == "axis":
                        fields["axis"] = np.array([float(x) for x in parts[1:4]], dtype=float)
                        if len(parts) > 4:
                            fields["axis_order"] = parts[4].upper()
                    elif key == "dof":
                        fields["dof"] = [p.lower() for p in parts[1:]]
                    i += 1
                name = str(fields["name"])
                bones[name] = Bone(
                    name=name,
                    direction=np.asarray(fields["direction"], dtype=float),
                    length=float(fields["length"]),
                    axis=np.asarray(fields["axis"], dtype=float),
                    dof=list(fields["dof"]),
                    axis_order=str(fields["axis_order"]),
                )
                i += 1
            continue
        if raw.startswith(":hierarchy"):
            i += 1
            children_of_root: list[str] = []
            while i < n and lines[i].strip() != "end":
                parts = lines[i].split()
                if parts and parts[0] not in {":hierarchy", "begin"}:
                    parent, *kids = parts
                    for child in kids:
                        if parent == "root":
                            children_of_root.append(child)
                            bones[child].parent = "root"
                        else:
                            bones[parent].children.append(child)
                            bones[child].parent = parent
                i += 1
            # Synthetic root bone so the hierarchy is complete.
            bones["root"] = Bone(
                name="root",
                direction=np.zeros(3),
                length=0.0,
                axis=np.zeros(3),
                dof=["tx", "ty", "tz", "rx", "ry", "rz"],
                children=children_of_root,
            )
            return Skeleton(bones=bones, root_order=tuple(root_order), scale=scale)
        i += 1
    raise ValueError(f"No :hierarchy section in {path}")


def parse_amc(path: Path | str) -> list[dict[str, np.ndarray]]:
    """Parse an Acclaim motion file into a list of per-bone angle arrays."""
    path = Path(path)
    lines = _strip_lines(path)
    i = 0
    while i < len(lines) and lines[i].strip() != ":DEGREES":
        i += 1
    if i >= len(lines):
        raise ValueError(f"No :DEGREES section in {path}")
    frames: list[dict[str, np.ndarray]] = []
    current: dict[str, np.ndarray] | None = None
    for line in lines[i + 1 :]:
        parts = line.split()
        if not parts:
            continue
        if parts[0].isdigit():
            if current is not None:
                frames.append(current)
            current = {}
            continue
        if current is None:
            continue
        current[parts[0]] = np.array([float(v) for v in parts[1:]], dtype=float)
    if current is not None:
        frames.append(current)
    return frames


def forward_kinematics(skeleton: Skeleton, frames: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Return world-frame joint positions in metres, one ``(T, 3)`` array per bone.

    The Acclaim local transform is ``C M C^{-1}``, where ``C`` is the bone
    axis matrix and ``M`` is the motion Euler matrix (dof channels, degrees).
    The child landmark is then ``parent + length * R @ direction``.
    Root translations are multiplied by the same metres scale as the bones.
    """
    n = len(frames)
    if n == 0:
        return {name: np.zeros((0, 3)) for name in skeleton.bones}
    order = skeleton.topological_order()
    pos = {name: np.zeros((n, 3)) for name in skeleton.bones}
    rot = {name: np.zeros((n, 3, 3)) for name in skeleton.bones}

    # Root translation and rotation.
    root_vals = np.zeros((n, len(skeleton.root_order)))
    for i, motion in enumerate(frames):
        root_vals[i, : len(motion["root"])] = motion["root"]
    mapping = {channel: root_vals[:, j] for j, channel in enumerate(skeleton.root_order)}
    pos["root"][:, 0] = mapping["TX"] * skeleton.scale
    pos["root"][:, 1] = mapping["TY"] * skeleton.scale
    pos["root"][:, 2] = mapping["TZ"] * skeleton.scale
    rot["root"] = euler_xyz_matrices(mapping["RX"], mapping["RY"], mapping["RZ"])

    dof_index = {"rx": 0, "ry": 1, "rz": 2}
    for name in order:
        bone = skeleton.bones[name]
        parent = bone.parent if bone.parent is not None else "root"
        angles = np.zeros((n, 3))
        if bone.dof:
            for i, motion in enumerate(frames):
                vals = motion.get(name)
                if vals is None:
                    continue
                for k, channel in enumerate(bone.dof):
                    if channel in dof_index and k < len(vals):
                        angles[i, dof_index[channel]] = vals[k]
        C = bone.C
        Cinv = C.T
        M = euler_xyz_matrices(angles[:, 0], angles[:, 1], angles[:, 2])
        # R = R_parent @ C @ M @ Cinv
        local = (C @ M) @ Cinv
        rot[name] = rot[parent] @ local
        direction = bone.direction.astype(float)
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction = direction / norm
        # (T, 3) = (T, 3, 3) @ (3,)
        pos[name] = pos[parent] + bone.length * (rot[name] @ direction)
    return pos


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("Zero-length direction vector")
    return v / n


def canonicalize_positions(positions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Rotate a trial into a right-handed frame: X anterior, Y left, Z up.

    The vertical axis is the world axis that best separates the pelvis
    from the feet. The anterior axis is the first principal component of
    the pelvis trajectory in the horizontal plane, signed so that mean
    pelvis velocity is positive.
    """
    if "pelvis" not in positions:
        raise KeyError("canonicalize_positions expects anatomical landmark names")
    pelvis = positions["pelvis"]
    toes = 0.5 * (positions["l_toes"] + positions["r_toes"])
    delta = pelvis.mean(axis=0) - toes.mean(axis=0)
    up_i = int(np.argmax(np.abs(delta)))
    up = np.zeros(3)
    up[up_i] = 1.0 if delta[up_i] >= 0 else -1.0

    # Project pelvis motion onto the plane perpendicular to up.
    horiz = pelvis - pelvis.mean(axis=0)
    horiz = horiz - np.outer(horiz @ up, up)
    # PCA of the horizontal path.
    if len(horiz) < 2 or np.linalg.norm(horiz) < 1e-9:
        # Fall back to a world axis that is not up.
        fwd = np.zeros(3)
        fwd[(up_i + 1) % 3] = 1.0
        fwd = _unit(fwd - np.dot(fwd, up) * up)
    else:
        cov = horiz.T @ horiz
        eigvals, eigvecs = np.linalg.eigh(cov)
        fwd = eigvecs[:, int(np.argmax(eigvals))]
        fwd = _unit(fwd - np.dot(fwd, up) * up)
        travel = pelvis[-1] - pelvis[0]
        if np.dot(travel, fwd) < 0:
            fwd = -fwd
    # Y = Z × X  (left = up × anterior)
    left = _unit(np.cross(up, fwd))
    # Re-orthogonalise in case of numerical drift.
    fwd = _unit(np.cross(left, up))
    rot = np.stack([fwd, left, up], axis=0)  # rows are the new basis
    return {name: (coords @ rot.T) for name, coords in positions.items()}


def anatomical_positions(bone_positions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Rename ASF bones to anatomical landmarks and drop unused bones."""
    missing = [bone for bone in LANDMARKS.values() if bone not in bone_positions]
    if missing:
        raise KeyError(f"Skeleton is missing expected bones: {missing}")
    return {name: bone_positions[bone].copy() for name, bone in LANDMARKS.items()}


def load_asf_amc(
    asf_path: Path | str,
    amc_path: Path | str,
    *,
    scale: float = CMU_METERS_PER_RAW,
    canonicalize: bool = True,
) -> dict[str, np.ndarray]:
    """Parse a trial and return anatomical landmark trajectories in metres."""
    skeleton = parse_asf(asf_path, scale=scale)
    frames = parse_amc(amc_path)
    bone_pos = forward_kinematics(skeleton, frames)
    landmarks = anatomical_positions(bone_pos)
    if canonicalize:
        landmarks = canonicalize_positions(landmarks)
    return landmarks
