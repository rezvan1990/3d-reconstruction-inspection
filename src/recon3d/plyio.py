"""Read and write point-cloud PLY files. Vertices only; later elements are ignored."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def read_ply(path: str | Path) -> dict:
    """Return points (N, 3) float64 and optional colors uint8 and deviation float64."""
    path = Path(path)
    with path.open("rb") as handle:
        header_lines: list[str] = []
        while True:
            raw = handle.readline()
            if not raw:
                raise ValueError(f"{path} ended before end_header")
            line = raw.decode("ascii", errors="replace").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        fmt, elements = _parse_header(header_lines)
        if not elements or elements[0][0] != "vertex":
            raise ValueError(f"{path} has no vertex element")
        name, count, props = elements[0]
        del name
        if fmt == "ascii":
            points, colors, deviation = _read_ascii(handle, count, props)
        else:
            little = fmt == "binary_little_endian"
            points, colors, deviation = _read_binary(handle, count, props, little)
    return {"points": points, "colors": colors, "deviation": deviation}


def write_ply(
    path: str | Path,
    points: np.ndarray,
    colors: np.ndarray | None = None,
    deviation: np.ndarray | None = None,
    comment: str = "positions in the reconstruction frame; deviation is metres",
) -> None:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    count = len(points)
    if colors is None:
        colors = np.full((count, 3), 180, dtype=np.uint8)
    else:
        colors = np.asarray(colors, dtype=np.uint8).reshape(count, 3)
    has_dev = deviation is not None
    if has_dev:
        deviation = np.asarray(deviation, dtype=np.float32).reshape(count)
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"comment {comment}",
        f"element vertex {count}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]
    if has_dev:
        header.append("property float deviation")
    header.append("end_header")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype_fields = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    if has_dev:
        dtype_fields.append(("deviation", "<f4"))
    data = np.empty(count, dtype=np.dtype(dtype_fields))
    data["x"] = points[:, 0]
    data["y"] = points[:, 1]
    data["z"] = points[:, 2]
    data["red"] = colors[:, 0]
    data["green"] = colors[:, 1]
    data["blue"] = colors[:, 2]
    if has_dev:
        data["deviation"] = deviation
    with path.open("wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        data.tofile(handle)


def _parse_header(lines: list[str]) -> tuple[str, list[tuple[str, int, list[tuple[str, str]]]]]:
    fmt = "ascii"
    elements: list[tuple[str, int, list[tuple[str, str]]]] = []
    current: tuple[str, int, list[tuple[str, str]]] | None = None
    for line in lines:
        if not line or line.startswith("comment") or line.startswith("obj_info"):
            continue
        parts = line.split()
        if not parts or parts[0] == "ply" or parts[0] == "end_header":
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            if current is not None:
                elements.append(current)
            current = (parts[1], int(parts[2]), [])
        elif parts[0] == "property" and current is not None:
            if parts[1] == "list":
                current[2].append(("list", parts[-1]))
            else:
                current[2].append((parts[1], parts[2]))
    if current is not None:
        elements.append(current)
    return fmt, elements


def _read_binary(handle, count: int, props: list[tuple[str, str]], little: bool) -> tuple:
    fields = []
    endian = "<" if little else ">"
    for type_name, prop_name in props:
        if type_name == "list":
            raise ValueError("list properties on vertices are not supported")
        if type_name not in _PLY_TYPES:
            raise ValueError(f"unknown PLY type {type_name}")
        fields.append((prop_name, endian + _PLY_TYPES[type_name]))
    data = np.fromfile(handle, dtype=np.dtype(fields), count=count)
    points = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
    colors = None
    if "red" in data.dtype.names and "green" in data.dtype.names and "blue" in data.dtype.names:
        colors = np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(np.uint8)
    deviation = data["deviation"].astype(np.float64) if "deviation" in data.dtype.names else None
    return points, colors, deviation


def _read_ascii(handle, count: int, props: list[tuple[str, str]]) -> tuple:
    names = [name for _typ, name in props]
    rows = []
    for _ in range(count):
        raw = handle.readline()
        if not raw:
            break
        tokens = raw.split()
        rows.append(tokens[: len(names)])
    if len(rows) != count:
        raise ValueError(f"expected {count} vertices, read {len(rows)}")
    index = {name: i for i, name in enumerate(names)}
    points = np.array([[float(row[index["x"]]), float(row[index["y"]]), float(row[index["z"]])] for row in rows])
    colors = None
    if all(name in index for name in ("red", "green", "blue")):
        colors = np.array(
            [[int(float(row[index[c]])) for c in ("red", "green", "blue")] for row in rows],
            dtype=np.uint8,
        )
    deviation = None
    if "deviation" in index:
        deviation = np.array([float(row[index["deviation"]]) for row in rows], dtype=np.float64)
    return points, colors, deviation
