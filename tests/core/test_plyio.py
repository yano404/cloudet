import numpy as np
import pytest

from cloudet.core.plyio import iter_ply_xyz, read_ply_xyz, read_ply_xyz_rows, write_ply_xyz


@pytest.fixture
def source_file(tmp_path):
    return tmp_path / "points.ply"


def test_roundtrip_binary(source_file):
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1000, 1000, size=(1234, 3))
    write_ply_xyz(source_file, pts, binary=True)
    back = read_ply_xyz(source_file)
    assert back.shape == pts.shape
    assert np.array_equal(back, pts)  # double precision, bit-exact


def test_roundtrip_ascii(source_file):
    rng = np.random.default_rng(1)
    pts = rng.uniform(-1000, 1000, size=(57, 3))
    write_ply_xyz(source_file, pts, binary=False)
    back = read_ply_xyz(source_file)
    assert np.allclose(back, pts, atol=1e-9)


@pytest.mark.parametrize("binary", [False, True], ids=["ascii", "binary"])
def test_rejects_negative_vertex_number(source_file, binary):
    write_ply_xyz(source_file, np.eye(3), binary=binary)

    with pytest.raises(IndexError, match="vertex rows outside"):
        read_ply_xyz_rows(source_file, [-1])


@pytest.fixture
def extra_properties_file(source_file):
    n = 10
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property double x\nproperty double y\nproperty double z\n"
        "property float intensity\n"
        "end_header\n"
    )
    dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("i", "<f4")])
    data = np.zeros(n, dtype=dtype)
    data["x"] = np.arange(n)
    data["y"] = 2.0 * np.arange(n)
    data["z"] = -1.5
    with source_file.open("wb") as f:
        f.write(header.encode())
        data.tofile(f)
    expected = np.column_stack([data[axis] for axis in "xyz"])
    return source_file, expected


def test_extra_properties_skipped(extra_properties_file):
    source_file, expected = extra_properties_file
    assert np.array_equal(read_ply_xyz(source_file), expected)


def test_float32_xyz_only(tmp_path):
    n = 500
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "end_header\n"
    )
    pts = np.column_stack([
        np.arange(n, dtype=np.float32),
        np.arange(n, dtype=np.float32) * 2,
        np.full(n, -3.5, dtype=np.float32),
    ])
    path = tmp_path / "f32.ply"
    with open(path, "wb") as f:
        f.write(header.encode())
        pts.astype("<f4").tofile(f)
    back = read_ply_xyz(path)
    assert back.shape == (n, 3)
    assert np.allclose(back[:, 0], np.arange(n))
    assert np.allclose(back[:, 1], np.arange(n) * 2)
    assert np.all(back[:, 2] == -3.5)


def test_chunks_preserve_vertex_rows(extra_properties_file):
    """Memory-mapped chunks retain the original vertex numbers and values."""
    source_file, expected = extra_properties_file
    chunks = list(iter_ply_xyz(source_file, chunk=4))
    assert [first for first, _ in chunks] == [0, 4, 8]
    for first, coordinates in chunks:
        assert np.array_equal(coordinates, expected[first:first + len(coordinates)])


def test_truncated_file_raises(tmp_path):
    pts = np.zeros((100, 3))
    path = tmp_path / "trunc.ply"
    write_ply_xyz(path, pts)
    raw = path.read_bytes()
    path.write_bytes(raw[:-100])
    with pytest.raises(ValueError, match="truncated"):
        read_ply_xyz(path)
