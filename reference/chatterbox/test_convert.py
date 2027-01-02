"""The converted files hold the original's values. Run: python -m pytest test_convert.py"""
import struct
from pathlib import Path

import numpy as np
import pytest

import convert
import source


def read(path: Path) -> dict[str, tuple[int, tuple[int, ...], bytes]]:
    """A reader of its own, so that the writer is not checked with itself."""
    file = path.read_bytes()
    assert file[:4] == b"KTW1"
    out = {}
    for i in range(struct.unpack_from("<I", file, 8)[0]):
        name, kind, dimensions, *shape, offset, size, _ = struct.unpack_from("<80sII4IQQQ", file, 16 + 128 * i)
        assert offset % 64 == 0
        out[name.rstrip(b"\0").decode()] = kind, tuple(shape[:dimensions]), file[offset:offset + size]
    return out


def unpacked(shape, values):
    outputs, inputs, taps = shape
    blocks = values.reshape(-1, taps, inputs, 8).transpose(0, 3, 2, 1).reshape(-1, inputs, taps)
    assert not blocks[outputs:].any()
    return blocks[:outputs]


def int8(shape, data):
    """The values, and half a scale for each."""
    outputs, inputs = -(-shape[0] // 8) * 8, -(-shape[1] // 64) * 64
    whole = np.frombuffer(data, np.int8, outputs * inputs).reshape(-1, inputs // 8, 8, 8)
    whole = whole.transpose(0, 2, 1, 3).reshape(outputs, inputs)
    scales = np.frombuffer(data, np.float32, offset=outputs * inputs).reshape(-1, inputs // 64, 8)
    scales = scales.transpose(0, 2, 1).reshape(outputs, -1).repeat(64, 1)
    return (whole * scales)[:shape[0], :shape[1]], (scales / 2)[:shape[0], :shape[1]]


@pytest.fixture(scope="module")
def expected(request):
    return convert.tensors(source.load(model=request.param))


# Turbo differs from Nano only in the size of the language part, so one precision is enough for it.
@pytest.mark.parametrize("expected, model, precision", [("nano", "nano", "fp32"), ("nano", "nano", "mixed"),
                                                        ("turbo", "turbo", "mixed")], indirect=["expected"])
def test_values_survive(expected, model, precision, tmp_path):
    weights, voice = map(read, convert.convert(source.folder(model), tmp_path, precision, model))
    kinds = set()
    for name, value in expected.items():
        kind, shape, data = weights[name]
        kinds.add(kind)
        if kind in (4, 5):
            with np.errstate(over="raise"):
                value = value.astype(np.float16)
        if kind == 6:
            actual, half = int8(shape, data)
            assert (np.abs(actual - value) <= half * 1.0001).all(), name
            continue
        actual = np.frombuffer(data, np.float16 if kind in (4, 5) else np.float32)
        actual = unpacked(shape, actual) if kind in (1, 4) else actual.reshape(shape)
        assert np.array_equal(actual.reshape(value.shape), value), name
    assert kinds == ({0, 1} if precision == "fp32" else {0, 1, 4, 5, 6})
    assert np.frombuffer(voice["original.clip_mel"][2], np.float32).size == 80 * 2 * voice["original.clip"][1][0]


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_cloning_values_survive(precision, tmp_path):
    expected = convert.cloning_tensors(source.load())
    weights, kinds = read(convert.convert_cloning(source.folder(), tmp_path, precision)), set()
    assert weights.keys() == expected.keys()
    for name, value in expected.items():
        kind, shape, data = weights[name]
        kinds.add(kind)
        dtype = np.float16 if kind == 4 else np.float32
        with np.errstate(over="raise"):
            value = value.astype(np.float32).astype(dtype)
        actual = np.frombuffer(data, dtype)
        actual = unpacked(shape, actual) if kind in (1, 4) else actual.reshape(shape)
        assert np.array_equal(actual.reshape(value.shape), value), name
    assert kinds == ({0, 1} if precision == "fp32" else {0, 1, 4})


def test_phases_make_the_transposed_convolution():
    """The parts of `voc.ups` give what PyTorch's layer gives."""
    import torch
    model = source.load()
    layer = model.s3gen.mel2wav.ups[1]
    x = torch.randn(1, layer.in_channels, 20)
    expected = layer(x)[0]
    all_ = convert.tensors(model)
    rate, cut = layer.stride[0], layer.padding[0]
    whole = torch.zeros(len(expected), 24 * rate)
    for phase in range(rate):
        weight = torch.from_numpy(all_[f"voc.ups.1.phase.{phase}.weight"].copy())
        part = torch.nn.functional.conv1d(x, weight, padding=weight.shape[2] - 1)[0]
        whole[:, phase::rate][:, :part.shape[1]] = part
    whole = whole[:, cut:cut + expected.shape[1]] + layer.bias[:, None]
    assert torch.allclose(whole, expected, atol=1e-5)


def test_identity_changes_with_every_record():
    def identity(*records):
        out = convert.Writer()
        for name, value in records:
            out.add(name, np.float32(value))
        convert.write_identity(out)
        return out.items[-1][3]
    first = identity(("a", [1, 2]), ("b", [3]))
    assert len(first) == 32 and first == identity(("a", [1, 2]), ("b", [3]))
    others = [identity(("a", [1, 2]), ("b", [4])), identity(("a", [1, 5]), ("b", [3])), identity(("a", [1, 2]), ("c", [3])),
              identity(("a", [1, 2])), identity(("a", [[1, 2]]), ("b", [3])), identity(("a", [1]), ("b", [2, 3]))]
    assert first not in others and len(set(others)) == len(others)


def test_wrong_file_is_refused(tmp_path):
    for name in source.FILES["nano"]:
        (tmp_path / name).symlink_to((source.folder() / name).resolve())
    (tmp_path / "conds.pt").unlink()
    (tmp_path / "conds.pt").write_bytes(b"something else")
    with pytest.raises(SystemExit, match="conds.pt is not the file"):
        convert.convert(tmp_path, tmp_path / "out", "mixed")
    assert not (tmp_path / "out").exists()
