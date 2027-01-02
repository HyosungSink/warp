# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for APIC texture serialization.

These tests verify that wp.Texture1D, wp.Texture2D, and wp.Texture3D objects
are serialized and restored in saved APIC (.wrp) graphs across direct kernel
arguments, structs, arrays of textures and structs, mipmaps, dtypes, and
backward passes on both CPU and CUDA.
"""

import gc
import os
import struct
import tempfile
import textwrap
import unittest

import numpy as np

import warp as wp
from warp._src.texture import texture2d_t
from warp.tests.test_apic import (
    _APIC_FILE_HEADER_PREFIX,
    _APIC_SECTION_ENTRY,
    _APIC_SECTION_METADATA,
    _find_apic_section,
)
from warp.tests.unittest_utils import (
    add_function_test,
    get_test_devices_with_cuda_graph_module_load,
    run_python_subprocess,
    suppress_native_error_output,
)

# Must match warp/native/apic_types.h.
_APIC_SECTION_TEXTURES = 4
_APIC_TEXTURE_RECORD = struct.Struct("<QQiii11B9s")
_APIC_PTR_LOCATION = struct.Struct("<IQQQ")


# ---------------------------------------------------------------------------
# Structs and kernels (declared at module scope so the module builds once)
# ---------------------------------------------------------------------------


@wp.struct
class TextureHolder:
    tex: wp.Texture2D
    scale: float


@wp.struct
class OuterTextureHolder:
    inner: TextureHolder
    bias: float


@wp.struct
class MeshAndTextureHolder:
    mesh: wp.handle
    tex: wp.Texture2D


@wp.kernel
def sample_tex2d_kernel(tex: wp.Texture2D, out: wp.array[float]):
    out[0] = wp.texture_sample(tex, wp.vec2(0.5, 0.5), dtype=float)


@wp.kernel
def sample_tex2d_uvs_kernel(tex: wp.Texture2D, uvs: wp.array[wp.vec2], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = wp.texture_sample(tex, uvs[tid], dtype=float)


@wp.kernel
def sample_tex1d_3d_kernel(
    tex1d: wp.Texture1D,
    tex3d: wp.Texture3D,
    u1d: wp.array[float],
    uvw3d: wp.array[wp.vec3],
    out: wp.array[float],
):
    tid = wp.tid()
    out[tid] = wp.texture_sample(tex1d, u1d[tid], dtype=float)
    out[tid + 4] = wp.texture_sample(tex3d, uvw3d[tid], dtype=float)


@wp.kernel
def sample_struct_and_arrays_kernel(
    direct_holder: TextureHolder,
    holders: wp.array[TextureHolder],
    tex_array: wp.array[wp.Texture2D],
    nested: wp.array[OuterTextureHolder],
    strided_holders: wp.array[TextureHolder],
    out: wp.array[float],
):
    uv = wp.vec2(0.5, 0.5)
    out[0] = direct_holder.scale * wp.texture_sample(direct_holder.tex, uv, dtype=float)
    out[1] = holders[0].scale * wp.texture_sample(holders[0].tex, uv, dtype=float)
    out[2] = holders[1].scale * wp.texture_sample(holders[1].tex, uv, dtype=float)
    out[3] = wp.texture_sample(tex_array[0], uv, dtype=float)
    out[4] = wp.texture_sample(tex_array[1], uv, dtype=float)
    out[5] = nested[0].inner.scale * wp.texture_sample(nested[0].inner.tex, uv, dtype=float) + nested[0].bias
    out[6] = strided_holders[0].scale * wp.texture_sample(strided_holders[0].tex, uv, dtype=float)
    out[7] = strided_holders[1].scale * wp.texture_sample(strided_holders[1].tex, uv, dtype=float)


@wp.kernel
def sample_holder_array_kernel(holders: wp.array[TextureHolder], out: wp.array[float]):
    h = holders[0]
    if h.tex.width > 0:
        out[0] = h.scale * wp.texture_sample(h.tex, wp.vec2(0.5, 0.5), dtype=float)
    else:
        out[0] = 0.0


@wp.kernel
def overwrite_holder_output_kernel(
    tex: wp.Texture2D,
    holders: wp.array[TextureHolder],
    out: wp.array[float],
):
    tid = wp.tid()
    h = TextureHolder()
    h.tex = tex
    h.scale = float(tid + 1)
    holders[tid] = h
    out[tid] = holders[tid].scale * wp.texture_sample(holders[tid].tex, wp.vec2(0.5, 0.5), dtype=float)


@wp.kernel
def sample_mesh_and_texture_kernel(holders: wp.array[MeshAndTextureHolder], out: wp.array[float]):
    h = holders[0]
    p = wp.mesh_get_point(h.mesh, 1)
    t = wp.texture_sample(h.tex, wp.vec2(0.5, 0.5), dtype=float)
    out[0] = p[0]
    out[1] = t


@wp.kernel
def sample_mipmap_lods_kernel(tex: wp.Texture2D, lods: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    # Off-center coordinate so every mipmap level evaluates to a distinct value.
    out[tid] = wp.texture_sample(tex, wp.vec2(0.125, 0.125), lod=lods[tid], dtype=float)


@wp.kernel
def sample_dtypes_channels_kernel(
    tex_u8_rgba: wp.Texture2D,
    tex_f16_rg: wp.Texture2D,
    tex_i32: wp.Texture2D,
    out: wp.array[float],
):
    uv = wp.vec2(0.5, 0.5)
    c4 = wp.texture_sample(tex_u8_rgba, uv, dtype=wp.vec4)
    c2 = wp.texture_sample(tex_f16_rg, uv, dtype=wp.vec2)
    c1 = wp.texture_sample(tex_i32, uv, dtype=float)
    out[0] = c4[0]
    out[1] = c4[1]
    out[2] = c4[2]
    out[3] = c4[3]
    out[4] = c2[0]
    out[5] = c2[1]
    out[6] = c1


@wp.kernel
def sample_null_texture_kernel(tex: wp.Texture2D, holder: TextureHolder, out: wp.array[float]):
    out[0] = float(tex.width)
    out[1] = float(holder.tex.width) + holder.scale


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_REPLAY_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import warp as wp

    graph_path, device, result_path = sys.argv[1:4]
    specs = sys.argv[4:]

    # No texture is created in this process: loading must recreate every
    # serialized texture and remap handles before replay.
    graph = wp.capture_load(graph_path, device=device)
    wp.capture_launch(graph)
    wp.synchronize_device(device)

    outputs = {}
    for spec in specs:
        name, shape_str = spec.split(":", 1)
        shape = tuple(int(dim) for dim in shape_str.split(","))
        arr = wp.zeros(shape, dtype=float, device=device)
        graph.get_param(name, arr)
        outputs[name] = arr.numpy()

    np.savez(result_path, **outputs)
    """
)


def _replay_in_new_process(test, device, graph_path, outputs_spec):
    """Replay a saved graph in a fresh subprocess and return named float arrays."""
    result_path = graph_path + "_result.npz"
    spec_args = [f"{name}:{','.join(str(d) for d in shape)}" for name, shape in outputs_spec.items()]
    result = run_python_subprocess(
        _REPLAY_SCRIPT, graph_path, str(device), result_path, *spec_args, hide_gpu=device.is_cpu, timeout=60
    )
    test.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    with np.load(result_path) as data:
        return {name: data[name] for name in outputs_spec}


def _read_capture_bytes(stem):
    """Read a saved ``.wrp`` file and its companion ``_modules`` directory into memory."""
    with open(stem + ".wrp", "rb") as f:
        wrp_bytes = f.read()
    modules = {}
    modules_dir = stem + "_modules"
    if os.path.isdir(modules_dir):
        for name in sorted(os.listdir(modules_dir)):
            with open(os.path.join(modules_dir, name), "rb") as f:
                modules[name] = f.read()
    return wrp_bytes, modules


def _replace_section_bytes(wrp_bytes, section_type, new_payload):
    """Return a copy of ``wrp_bytes`` with ``section_type`` redirected to ``new_payload``."""
    data = bytearray(wrp_bytes)
    _, _, _, section_count, table_offset = _APIC_FILE_HEADER_PREFIX.unpack_from(data)
    for i in range(section_count):
        entry_offset = table_offset + i * _APIC_SECTION_ENTRY.size
        stype, flags, _, _, _ = _APIC_SECTION_ENTRY.unpack_from(data, entry_offset)
        if stype == section_type:
            new_offset = len(data)
            data.extend(new_payload)
            _APIC_SECTION_ENTRY.pack_into(
                data, entry_offset, stype, flags, new_offset, len(new_payload), len(new_payload)
            )
            return bytes(data)
    raise ValueError(f"Section {section_type} not found")


def _strip_section_bytes(wrp_bytes, section_type):
    """Return a copy of ``wrp_bytes`` with ``section_type`` removed from its section table."""
    data = bytearray(wrp_bytes)
    magic, version, flags, section_count, table_offset = _APIC_FILE_HEADER_PREFIX.unpack_from(data)
    kept = []
    for i in range(section_count):
        entry_offset = table_offset + i * _APIC_SECTION_ENTRY.size
        entry = data[entry_offset : entry_offset + _APIC_SECTION_ENTRY.size]
        stype = _APIC_SECTION_ENTRY.unpack_from(entry)[0]
        if stype != section_type:
            kept.append(bytes(entry))
    if len(kept) == section_count:
        raise ValueError(f"Section {section_type} not found")
    new_table_offset = len(data)
    for entry in kept:
        data.extend(entry)
    _APIC_FILE_HEADER_PREFIX.pack_into(data, 0, magic, version, flags, len(kept), new_table_offset)
    return bytes(data)


def _serialized_texture_count(wrp_path):
    """Return the serialized texture count in ``wrp_path``, or ``None`` if absent."""
    with open(wrp_path, "rb") as f:
        wrp_data = f.read()
    try:
        tex_offset, _ = _find_apic_section(wrp_data, _APIC_SECTION_TEXTURES)
    except ValueError:
        return None
    return struct.unpack_from("<I", wrp_data, tex_offset)[0]


# ---------------------------------------------------------------------------
# Device-parameterized tests
# ---------------------------------------------------------------------------


def test_save_load_texture_2d_new_process(test, device):
    """Restore a Texture2D kernel argument and sample it in a fresh process."""
    tex = wp.Texture2D(np.ones((2, 2), dtype=np.float32), device=device)
    out = wp.zeros(1, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(sample_tex2d_kernel, 1, inputs=[tex, out], device=device)

    wp.capture_launch(capture.graph)
    expected = out.numpy().copy()
    np.testing.assert_allclose(expected, np.array([1.0], dtype=np.float32))
    out.zero_()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tex2d")
        wp.capture_save(capture.graph, path, outputs={"out": out})
        loaded = _replay_in_new_process(test, device, path, {"out": (1,)})["out"]
        np.testing.assert_allclose(loaded, expected)


def test_save_load_texture_1d_and_3d_new_process(test, device):
    """Restore Texture1D and Texture3D with custom addressing, filtering, and coordinates."""
    data1d = np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float32)
    tex1d = wp.Texture1D(
        data1d,
        filter_mode=wp.TextureFilterMode.CLOSEST,
        address_mode=wp.TextureAddressMode.WRAP,
        normalized_coords=True,
        device=device,
    )
    data3d = np.arange(2 * 3 * 4, dtype=np.float32).reshape((2, 3, 4))
    tex3d = wp.Texture3D(
        data3d,
        filter_mode=wp.TextureFilterMode.LINEAR,
        address_mode=(
            wp.TextureAddressMode.CLAMP,
            wp.TextureAddressMode.MIRROR,
            wp.TextureAddressMode.BORDER,
        ),
        normalized_coords=False,
        device=device,
    )
    u1d = wp.array([0.125, 0.375, 1.125, -0.125], dtype=float, device=device)
    uvw3d = wp.array(
        [
            wp.vec3(0.5, 0.5, 0.5),
            wp.vec3(3.5, 2.5, 1.5),
            wp.vec3(1.5, 1.5, 0.5),
            wp.vec3(1.5, 1.5, 5.0),
        ],
        dtype=wp.vec3,
        device=device,
    )
    out = wp.zeros(8, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(sample_tex1d_3d_kernel, 4, inputs=[tex1d, tex3d, u1d, uvw3d, out], device=device)

    wp.capture_launch(capture.graph)
    expected = out.numpy().copy()
    out.zero_()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tex1d_3d")
        wp.capture_save(capture.graph, path, outputs={"out": out})
        loaded = _replay_in_new_process(test, device, path, {"out": (8,)})["out"]
        np.testing.assert_allclose(loaded, expected, atol=1e-5)


def test_save_load_texture_struct_and_arrays_new_process(test, device):
    """Restore textures stored in structs, nested structs, arrays, and strided views."""
    textures = [wp.Texture2D(np.full((2, 2), float(i + 1), dtype=np.float32), device=device) for i in range(5)]

    direct_holder = TextureHolder()
    direct_holder.tex = textures[0]
    direct_holder.scale = 2.0

    h0 = TextureHolder()
    h0.tex = textures[1]
    h0.scale = 3.0
    h1 = TextureHolder()
    h1.tex = textures[2]
    h1.scale = 4.0
    h2 = TextureHolder()
    h2.tex = textures[3]
    h2.scale = 5.0
    h3 = TextureHolder()
    h3.tex = textures[4]
    h3.scale = 6.0

    holders = wp.array([h0, h1], dtype=TextureHolder, device=device)
    tex_array = wp.array([textures[2], textures[3]], dtype=wp.Texture2D, device=device)

    outer = OuterTextureHolder()
    outer.inner = h2
    outer.bias = 0.5
    nested = wp.array([outer], dtype=OuterTextureHolder, device=device)

    # Strided view selects indices 0 and 2 from a 4-element struct array.
    backing = wp.array([h0, h1, h3, h2], dtype=TextureHolder, device=device)
    strided_holders = backing[::2]

    out = wp.zeros(8, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(
            sample_struct_and_arrays_kernel,
            1,
            inputs=[direct_holder, holders, tex_array, nested, strided_holders, out],
            device=device,
        )

    wp.capture_launch(capture.graph)
    expected = out.numpy().copy()
    np.testing.assert_allclose(expected, np.array([2.0, 6.0, 12.0, 3.0, 4.0, 20.5, 6.0, 30.0], dtype=np.float32))
    out.zero_()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tex_structs")
        wp.capture_save(capture.graph, path, outputs={"out": out})
        loaded = _replay_in_new_process(test, device, path, {"out": (8,)})["out"]
        np.testing.assert_allclose(loaded, expected)


def test_save_load_mesh_and_texture_in_same_struct_new_process(test, device):
    """Remap both a Mesh handle and a Texture2D inside the same struct array region."""
    points = wp.array([[0.0, 0.0, 0.0], [7.5, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3, device=device)
    indices = wp.array([0, 1, 2], dtype=int, device=device)
    mesh = wp.Mesh(points=points, indices=indices)
    tex = wp.Texture2D(np.full((2, 2), 4.25, dtype=np.float32), device=device)

    holder = MeshAndTextureHolder()
    holder.mesh = mesh.id
    holder.tex = tex
    holders = wp.array([holder], dtype=MeshAndTextureHolder, device=device)
    out = wp.zeros(2, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(sample_mesh_and_texture_kernel, 1, inputs=[holders, out], device=device)

    wp.capture_launch(capture.graph)
    expected = out.numpy().copy()
    np.testing.assert_allclose(expected, np.array([7.5, 4.25], dtype=np.float32))
    out.zero_()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "mesh_and_tex")
        wp.capture_save(capture.graph, path, outputs={"out": out})
        loaded = _replay_in_new_process(test, device, path, {"out": (2,)})["out"]
        np.testing.assert_allclose(loaded, expected)


def test_save_load_mipmapped_texture_new_process(test, device):
    """Restore all mipmap levels of a mipmapped Texture2D with distinct LOD samples."""
    # Mip 0 (4x4): texel (0,0) = 0.0; Mip 1 (2x2): (0+1+4+5)/4 = 2.5; Mip 2 (1x1): 7.5.
    base = np.arange(16, dtype=np.float32).reshape((4, 4))
    tex = wp.Texture2D(
        base,
        filter_mode=wp.TextureFilterMode.LINEAR,
        mip_filter_mode=wp.TextureFilterMode.LINEAR,
        num_mip_levels=3,
        normalized_coords=True,
        device=device,
    )
    lods = wp.array([0.0, 0.5, 1.0, 2.0], dtype=float, device=device)
    out = wp.zeros(4, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(sample_mipmap_lods_kernel, 4, inputs=[tex, lods, out], device=device)

    wp.capture_launch(capture.graph)
    expected = out.numpy().copy()
    np.testing.assert_allclose(expected, np.array([0.0, 1.25, 2.5, 7.5], dtype=np.float32), atol=1e-5)
    test.assertEqual(len(np.unique(np.round(expected, 3))), 4)
    out.fill_(-1.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tex_mipmap")
        wp.capture_save(capture.graph, path, outputs={"out": out})
        loaded = _replay_in_new_process(test, device, path, {"out": (4,)})["out"]
        np.testing.assert_allclose(loaded, expected, atol=1e-5)


def test_save_load_texture_dtypes_and_channels_new_process(test, device):
    """Restore uint8 RGBA, float16 RG, and int32 closest textures in a fresh process."""
    u8_data = np.broadcast_to(np.array([51, 102, 153, 255], dtype=np.uint8), (2, 2, 4)).copy()
    tex_u8 = wp.Texture2D(u8_data, filter_mode=wp.TextureFilterMode.LINEAR, device=device)

    f16_data = np.broadcast_to(np.array([1.25, -2.5], dtype=np.float16), (2, 2, 2)).copy()
    tex_f16 = wp.Texture2D(f16_data, filter_mode=wp.TextureFilterMode.LINEAR, device=device)

    i32_data = np.full((2, 2), -42, dtype=np.int32)
    tex_i32 = wp.Texture2D(i32_data, filter_mode=wp.TextureFilterMode.CLOSEST, device=device)

    out = wp.zeros(7, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(sample_dtypes_channels_kernel, 1, inputs=[tex_u8, tex_f16, tex_i32, out], device=device)

    wp.capture_launch(capture.graph)
    expected = out.numpy().copy()
    out.zero_()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tex_dtypes")
        wp.capture_save(capture.graph, path, outputs={"out": out})
        loaded = _replay_in_new_process(test, device, path, {"out": (7,)})["out"]
        np.testing.assert_allclose(loaded, expected, atol=1e-4)


def test_save_load_texture_backward_new_process(test, device):
    """Restore a Texture2D used in both forward and backward Tape launches."""
    # Linear ramp in u and v so coordinate gradients are non-zero and exact.
    data = np.array([[1.0, 3.0], [5.0, 7.0]], dtype=np.float32)
    tex = wp.Texture2D(data, filter_mode=wp.TextureFilterMode.LINEAR, normalized_coords=True, device=device)
    uvs = wp.array([wp.vec2(0.5, 0.5)], dtype=wp.vec2, requires_grad=True, device=device)
    out = wp.zeros(1, dtype=float, requires_grad=True, device=device)
    out.grad.fill_(1.0)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        tape = wp.Tape()
        with tape:
            wp.launch(sample_tex2d_uvs_kernel, 1, inputs=[tex, uvs, out], device=device)
        tape.backward()

    wp.capture_launch(capture.graph)
    expected_out = out.numpy().copy()
    expected_grad = uvs.grad.numpy().copy()
    np.testing.assert_allclose(expected_out, np.array([4.0], dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(expected_grad, np.array([[4.0, 8.0]], dtype=np.float32), atol=1e-4)

    # Clear outputs and reseed incoming adjoint so loaded replay must execute both passes.
    out.zero_()
    uvs.grad.zero_()
    out.grad.fill_(1.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tex_backward")
        wp.capture_save(capture.graph, path, outputs={"out": out, "uv_grad": uvs.grad})
        loaded = _replay_in_new_process(test, device, path, {"out": (1,), "uv_grad": (1, 2)})
        np.testing.assert_allclose(loaded["out"], expected_out, atol=1e-5)
        np.testing.assert_allclose(loaded["uv_grad"], expected_grad, atol=1e-4)


def test_save_load_null_texture_new_process(test, device):
    """Preserve null texture arguments and unset struct texture fields through save and load."""
    holder = TextureHolder()
    holder.scale = 3.5
    out = wp.zeros(2, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(sample_null_texture_kernel, 1, inputs=[None, holder, out], device=device)

    wp.capture_launch(capture.graph)
    expected = out.numpy().copy()
    np.testing.assert_allclose(expected, np.array([0.0, 3.5], dtype=np.float32))
    out.fill_(-1.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tex_null")
        wp.capture_save(capture.graph, path, outputs={"out": out})
        loaded = _replay_in_new_process(test, device, path, {"out": (2,)})["out"]
        np.testing.assert_allclose(loaded, expected)


def test_save_load_texture_from_bytes_and_repeated_save(test, device):
    """Refresh texture snapshots on repeated saves and support capture_load_from_bytes."""
    tex = wp.Texture2D(np.full((2, 2), 2.0, dtype=np.float32), device=device)
    out = wp.zeros(1, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(sample_tex2d_kernel, 1, inputs=[tex, out], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path1 = os.path.join(tmpdir, "save1")
        wp.capture_save(capture.graph, path1, outputs={"out": out})

        # Update texture contents and save the same captured graph again.
        tex.copy_from(np.full((2, 2), 9.0, dtype=np.float32))
        path2 = os.path.join(tmpdir, "save2")
        wp.capture_save(capture.graph, path2, outputs={"out": out})

        # Release both the texture and capture so the original native texture is destroyed.
        del tex, capture
        gc.collect()

        wrp1, mods1 = _read_capture_bytes(path1)
        loaded1 = wp.capture_load_from_bytes(wrp1, mods1, device=device)
        wp.capture_launch(loaded1)
        res1 = wp.zeros(1, dtype=float, device=device)
        loaded1.get_param("out", res1)
        np.testing.assert_allclose(res1.numpy(), np.array([2.0], dtype=np.float32))

        loaded2 = _replay_in_new_process(test, device, path2, {"out": (1,)})["out"]
        np.testing.assert_allclose(loaded2, np.array([9.0], dtype=np.float32))


def test_repeated_save_rebuilds_array_textures(test, device):
    """Rebuild serialized texture records per save without accumulating replaced entries."""
    tex_a = wp.Texture2D(np.full((2, 2), 3.0, dtype=np.float32), device=device)
    tex_b = wp.Texture2D(np.full((2, 2), 7.0, dtype=np.float32), device=device)
    tex_c = wp.Texture2D(np.full((2, 2), 11.0, dtype=np.float32), device=device)

    holder_a = TextureHolder()
    holder_a.tex = tex_a
    holder_a.scale = 2.0
    holders = wp.array([holder_a], dtype=TextureHolder, device=device)
    out = wp.zeros(1, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(sample_holder_array_kernel, 1, inputs=[holders, out], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Save 1: only texture A is referenced.
        path1 = os.path.join(tmpdir, "save_a")
        wp.capture_save(capture.graph, path1, outputs={"out": out})
        test.assertEqual(_serialized_texture_count(path1 + ".wrp"), 1)
        np.testing.assert_allclose(_replay_in_new_process(test, device, path1, {"out": (1,)})["out"], [6.0])

        # Replace A with B and destroy A; save 2 must contain only B (num_textures == 1).
        holder_b = TextureHolder()
        holder_b.tex = tex_b
        holder_b.scale = 2.0
        holders.assign(wp.array([holder_b], dtype=TextureHolder, device=device))
        del tex_a, holder_a
        gc.collect()

        path2 = os.path.join(tmpdir, "save_b")
        wp.capture_save(capture.graph, path2, outputs={"out": out})
        test.assertEqual(_serialized_texture_count(path2 + ".wrp"), 1)
        np.testing.assert_allclose(_replay_in_new_process(test, device, path2, {"out": (1,)})["out"], [14.0])

        # Clear the array entry; save 3 must omit APIC_SECTION_TEXTURES completely.
        holders.zero_()
        out.fill_(-1.0)
        path3 = os.path.join(tmpdir, "save_empty")
        wp.capture_save(capture.graph, path3, outputs={"out": out})
        test.assertIsNone(_serialized_texture_count(path3 + ".wrp"))
        np.testing.assert_allclose(_replay_in_new_process(test, device, path3, {"out": (1,)})["out"], [0.0])

        # Failed save after replacing with an invalid handle must not pollute a subsequent save.
        bad_holder = TextureHolder()
        bad_holder._ctype.tex = texture2d_t(0xDEADBEEF, 2, 2, 1, 2, 1, 1, 1, 1)
        bad_holder.scale = 1.0
        holders.assign(wp.array([bad_holder], dtype=TextureHolder, device=device))
        bad_path = os.path.join(tmpdir, "save_bad")
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"unresolved texture handle"):
                wp.capture_save(capture.graph, bad_path, outputs={"out": out})
        test.assertFalse(os.path.exists(bad_path + ".wrp"))

        holder_c = TextureHolder()
        holder_c.tex = tex_c
        holder_c.scale = 2.0
        holders.assign(wp.array([holder_c], dtype=TextureHolder, device=device))
        out.zero_()
        path4 = os.path.join(tmpdir, "save_c")
        wp.capture_save(capture.graph, path4, outputs={"out": out})
        test.assertEqual(_serialized_texture_count(path4 + ".wrp"), 1)
        np.testing.assert_allclose(_replay_in_new_process(test, device, path4, {"out": (1,)})["out"], [22.0])


def test_save_rejects_unresolved_array_textures_and_allows_uninitialized_output(test, device):
    """Reject expired or invalid array texture inputs while allowing uninitialized output storage."""
    wp.load_module(device=device)

    # 1. Expired array-only texture must be rejected at capture_save().
    expiring_tex = wp.Texture2D(np.full((2, 2), 5.0, dtype=np.float32), device=device)
    stale_handle = int(expiring_tex.id)
    holder = TextureHolder()
    holder.tex = expiring_tex
    holder.scale = 1.0
    holders = wp.array([holder], dtype=TextureHolder, device=device)
    out = wp.zeros(1, dtype=float, device=device)

    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(sample_holder_array_kernel, 1, inputs=[holders, out], device=device)

    del expiring_tex, holder
    gc.collect()

    with tempfile.TemporaryDirectory() as tmpdir:
        expired_path = os.path.join(tmpdir, "expired_array_tex")
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"unresolved texture handle"):
                wp.capture_save(capture.graph, expired_path, outputs={"out": out})
        test.assertFalse(os.path.exists(expired_path + ".wrp"))

        # 2. Pre-allocated output-only array containing stale bytes before first launch must succeed
        #    without leaking the stale handle into the saved snapshot or mutating caller memory.
        live_tex = wp.Texture2D(np.full((2, 2), 3.0, dtype=np.float32), device=device)
        stale_entry = TextureHolder()
        stale_entry._ctype.tex = texture2d_t(stale_handle, 2, 2, 1, 2, 1, 1, 1, 1)
        stale_entry.scale = 0.0
        out_holders = wp.array([stale_entry, stale_entry], dtype=TextureHolder, device=device)
        out2 = wp.zeros(2, dtype=float, device=device)

        with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as out_capture:
            wp.launch(overwrite_holder_output_kernel, 2, inputs=[live_tex], outputs=[out_holders, out2], device=device)

        output_path = os.path.join(tmpdir, "uninit_output")
        wp.capture_save(out_capture.graph, output_path, outputs={"out": out2})
        # Caller's live output array was not mutated by snapshot sanitization.
        live_slot_handle = struct.unpack_from("<Q", out_holders.numpy()[0]["tex"].tobytes())[0]
        test.assertEqual(live_slot_handle, stale_handle)
        loaded = _replay_in_new_process(test, device, output_path, {"out": (2,)})["out"]
        np.testing.assert_allclose(loaded, np.array([3.0, 6.0], dtype=np.float32))

        # 3. Transient uninitialized texture array allocated inside ScopedCapture must also succeed.
        out3 = wp.zeros(2, dtype=float, device=device)
        with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as transient_capture:
            scratch = wp.empty(2, dtype=TextureHolder, device=device)
            wp.launch(overwrite_holder_output_kernel, 2, inputs=[live_tex, scratch, out3], device=device)

        transient_path = os.path.join(tmpdir, "transient_output")
        wp.capture_save(transient_capture.graph, transient_path, outputs={"out": out3})
        loaded_t = _replay_in_new_process(test, device, transient_path, {"out": (2,)})["out"]
        np.testing.assert_allclose(loaded_t, np.array([3.0, 6.0], dtype=np.float32))
        wp.capture_launch(transient_capture.graph)
        np.testing.assert_allclose(out3.numpy(), np.array([3.0, 6.0], dtype=np.float32))


def test_save_rejects_invalid_raw_texture_descriptor(test, device):
    """Reject saving a graph that captures a raw texture descriptor with an invalid handle."""
    bogus = texture2d_t(0xDEADBEEF, 2, 2, 1, 2, 1, 1, 1, 1)
    out = wp.zeros(1, dtype=float, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as capture:
        wp.launch(sample_tex2d_kernel, 1, inputs=[bogus, out], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bad_tex")
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"failed to register texture handle"):
                wp.capture_save(capture.graph, path, outputs={"out": out})
        test.assertFalse(os.path.exists(path + ".wrp"))


def test_load_rejects_corrupt_textures_section(test, device):
    """Reject malformed, duplicate, absent, or incomplete texture sections on load."""
    tex = wp.Texture2D(np.ones((2, 2), dtype=np.float32), device=device)
    out = wp.zeros(1, dtype=float, device=device)
    holder = TextureHolder()
    holder.tex = tex
    holder.scale = 1.0
    holders = wp.array([holder], dtype=TextureHolder, device=device)

    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as direct_capture:
        wp.launch(sample_tex2d_kernel, 1, inputs=[tex, out], device=device)
    with wp.ScopedCapture(device=device, apic=True, force_module_load=False) as array_capture:
        wp.launch(sample_holder_array_kernel, 1, inputs=[holders, out], device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        direct_stem = os.path.join(tmpdir, "direct")
        array_stem = os.path.join(tmpdir, "array_only")
        wp.capture_save(direct_capture.graph, direct_stem, outputs={"out": out})
        wp.capture_save(array_capture.graph, array_stem, outputs={"out": out})

        direct_wrp, direct_mods = _read_capture_bytes(direct_stem)
        array_wrp, array_mods = _read_capture_bytes(array_stem)

        tex_offset, tex_size = _find_apic_section(direct_wrp, _APIC_SECTION_TEXTURES)
        valid_section = bytearray(direct_wrp[tex_offset : tex_offset + tex_size])

        # Truncated textures header.
        trunc_wrp = _replace_section_bytes(direct_wrp, _APIC_SECTION_TEXTURES, valid_section[:2])
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"Invalid APIC textures section header"):
                wp.capture_load_from_bytes(trunc_wrp, direct_mods, device=device)

        # Mismatched data_size in APICTextureRecord.
        bad_size = bytearray(valid_section)
        fields = list(_APIC_TEXTURE_RECORD.unpack_from(bad_size, 4))
        fields[1] += 4  # data_size
        _APIC_TEXTURE_RECORD.pack_into(bad_size, 4, *fields)
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"data size.*does not match expected"):
                wp.capture_load_from_bytes(
                    _replace_section_bytes(direct_wrp, _APIC_SECTION_TEXTURES, bad_size), direct_mods, device=device
                )

        # Invalid ndim.
        bad_ndim = bytearray(valid_section)
        fields = list(_APIC_TEXTURE_RECORD.unpack_from(bad_ndim, 4))
        fields[5] = 4  # ndim
        _APIC_TEXTURE_RECORD.pack_into(bad_ndim, 4, *fields)
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"invalid texture ndim"):
                wp.capture_load_from_bytes(
                    _replace_section_bytes(direct_wrp, _APIC_SECTION_TEXTURES, bad_ndim), direct_mods, device=device
                )

        # Non-zero reserved byte.
        bad_res = bytearray(valid_section)
        fields = list(_APIC_TEXTURE_RECORD.unpack_from(bad_res, 4))
        fields[16] = b"\x01" + b"\x00" * 8
        _APIC_TEXTURE_RECORD.pack_into(bad_res, 4, *fields)
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"non-zero reserved bytes"):
                wp.capture_load_from_bytes(
                    _replace_section_bytes(direct_wrp, _APIC_SECTION_TEXTURES, bad_res), direct_mods, device=device
                )

        # Duplicate APIC_SECTION_TEXTURES entry.
        magic, version, flags, sec_count, table_off = _APIC_FILE_HEADER_PREFIX.unpack_from(direct_wrp)
        dup_entry = _APIC_SECTION_ENTRY.pack(_APIC_SECTION_TEXTURES, 0, tex_offset, tex_size, tex_size)
        dup_wrp = bytearray(direct_wrp)
        new_table_off = len(dup_wrp)
        dup_wrp.extend(direct_wrp[table_off : table_off + sec_count * _APIC_SECTION_ENTRY.size])
        dup_wrp.extend(dup_entry)
        _APIC_FILE_HEADER_PREFIX.pack_into(dup_wrp, 0, magic, version, flags, sec_count + 1, new_table_off)
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"duplicate textures section"):
                wp.capture_load_from_bytes(bytes(dup_wrp), direct_mods, device=device)

        # Absent APIC_SECTION_TEXTURES section for a direct texture argument.
        absent_direct_wrp = _strip_section_bytes(direct_wrp, _APIC_SECTION_TEXTURES)
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"unresolved TEXTURE relocation"):
                wp.capture_load_from_bytes(absent_direct_wrp, direct_mods, device=device)

        # Absent APIC_SECTION_TEXTURES section for an array-only texture (detected via metadata locations).
        absent_array_wrp = _strip_section_bytes(array_wrp, _APIC_SECTION_TEXTURES)
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"unresolved texture handle"):
                wp.capture_load_from_bytes(absent_array_wrp, array_mods, device=device)

        # Empty APIC_SECTION_TEXTURES (num_textures == 0) for an array-only texture.
        empty_array_wrp = _replace_section_bytes(array_wrp, _APIC_SECTION_TEXTURES, struct.pack("<I", 0))
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"unresolved texture handle"):
                wp.capture_load_from_bytes(empty_array_wrp, array_mods, device=device)

        # Out-of-bounds texture pointer location in APIC_SECTION_METADATA.
        meta_offset, meta_size = _find_apic_section(array_wrp, _APIC_SECTION_METADATA)
        bad_meta = bytearray(array_wrp[meta_offset : meta_offset + meta_size])
        loc_off = len(bad_meta) - _APIC_PTR_LOCATION.size
        region_id = _APIC_PTR_LOCATION.unpack_from(bad_meta, loc_off)[0]
        _APIC_PTR_LOCATION.pack_into(bad_meta, loc_off, region_id, 1 << 30, 8, 1)
        bad_loc_wrp = _replace_section_bytes(array_wrp, _APIC_SECTION_METADATA, bad_meta)
        with suppress_native_error_output():
            with test.assertRaisesRegex(RuntimeError, r"texture relocation is out of bounds"):
                wp.capture_load_from_bytes(bad_loc_wrp, array_mods, device=device)


class TestApicTexture(unittest.TestCase):
    @unittest.skipUnless(wp.is_cuda_available() and wp.is_cpu_available(), "Requires both CPU and CUDA")
    def test_capture_rejects_wrong_device_texture(self):
        """Reject capturing or saving a texture allocated on a different device than the capture."""
        cpu_tex = wp.Texture2D(np.ones((2, 2), dtype=np.float32), device="cpu")
        cuda_out = wp.zeros(1, dtype=float, device="cuda:0")
        wp.load_module(device="cuda:0")
        with self.assertRaisesRegex(RuntimeError, r"cannot record texture on device"):
            with wp.ScopedCapture(device="cuda:0", apic=True, force_module_load=False):
                wp.launch(sample_tex2d_kernel, 1, inputs=[cpu_tex, cuda_out], device="cuda:0")

        cuda_tex = wp.Texture2D(np.ones((2, 2), dtype=np.float32), device="cuda:0")
        cpu_out = wp.zeros(1, dtype=float, device="cpu")
        wp.load_module(device="cpu")
        with self.assertRaisesRegex(RuntimeError, r"cannot record texture on device"):
            with wp.ScopedCapture(device="cpu", apic=True, force_module_load=False):
                wp.launch(sample_tex2d_kernel, 1, inputs=[cuda_tex, cpu_out], device="cpu")

        # Array-only wrong-device textures must also be rejected at capture_save().
        with tempfile.TemporaryDirectory() as tmpdir:
            cpu_holder = TextureHolder()
            cpu_holder.tex = cpu_tex
            cpu_holder.scale = 1.0
            cuda_holders = wp.array([cpu_holder], dtype=TextureHolder, device="cuda:0")
            with wp.ScopedCapture(device="cuda:0", apic=True, force_module_load=False) as cap_cuda:
                wp.launch(sample_holder_array_kernel, 1, inputs=[cuda_holders, cuda_out], device="cuda:0")
            with suppress_native_error_output():
                with self.assertRaisesRegex(RuntimeError, r"unresolved texture handle"):
                    wp.capture_save(cap_cuda.graph, os.path.join(tmpdir, "wrong_dev_cuda"), outputs={"out": cuda_out})

            cuda_holder = TextureHolder()
            cuda_holder.tex = cuda_tex
            cuda_holder.scale = 1.0
            cpu_holders = wp.array([cuda_holder], dtype=TextureHolder, device="cpu")
            with wp.ScopedCapture(device="cpu", apic=True, force_module_load=False) as cap_cpu:
                wp.launch(sample_holder_array_kernel, 1, inputs=[cpu_holders, cpu_out], device="cpu")
            with suppress_native_error_output():
                with self.assertRaisesRegex(RuntimeError, r"unresolved texture handle"):
                    wp.capture_save(cap_cpu.graph, os.path.join(tmpdir, "wrong_dev_cpu"), outputs={"out": cpu_out})


devices = get_test_devices_with_cuda_graph_module_load()

add_function_test(
    TestApicTexture, "test_save_load_texture_2d_new_process", test_save_load_texture_2d_new_process, devices=devices
)
add_function_test(
    TestApicTexture,
    "test_save_load_texture_1d_and_3d_new_process",
    test_save_load_texture_1d_and_3d_new_process,
    devices=devices,
)
add_function_test(
    TestApicTexture,
    "test_save_load_texture_struct_and_arrays_new_process",
    test_save_load_texture_struct_and_arrays_new_process,
    devices=devices,
)
add_function_test(
    TestApicTexture,
    "test_save_load_mesh_and_texture_in_same_struct_new_process",
    test_save_load_mesh_and_texture_in_same_struct_new_process,
    devices=devices,
)
add_function_test(
    TestApicTexture,
    "test_save_load_mipmapped_texture_new_process",
    test_save_load_mipmapped_texture_new_process,
    devices=devices,
)
add_function_test(
    TestApicTexture,
    "test_save_load_texture_dtypes_and_channels_new_process",
    test_save_load_texture_dtypes_and_channels_new_process,
    devices=devices,
)
add_function_test(
    TestApicTexture,
    "test_save_load_texture_backward_new_process",
    test_save_load_texture_backward_new_process,
    devices=devices,
)
add_function_test(
    TestApicTexture, "test_save_load_null_texture_new_process", test_save_load_null_texture_new_process, devices=devices
)
add_function_test(
    TestApicTexture,
    "test_save_load_texture_from_bytes_and_repeated_save",
    test_save_load_texture_from_bytes_and_repeated_save,
    devices=devices,
)
add_function_test(
    TestApicTexture,
    "test_repeated_save_rebuilds_array_textures",
    test_repeated_save_rebuilds_array_textures,
    devices=devices,
)
add_function_test(
    TestApicTexture,
    "test_save_rejects_unresolved_array_textures_and_allows_uninitialized_output",
    test_save_rejects_unresolved_array_textures_and_allows_uninitialized_output,
    devices=devices,
)
add_function_test(
    TestApicTexture,
    "test_save_rejects_invalid_raw_texture_descriptor",
    test_save_rejects_invalid_raw_texture_descriptor,
    devices=devices,
)
add_function_test(
    TestApicTexture,
    "test_load_rejects_corrupt_textures_section",
    test_load_rejects_corrupt_textures_section,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
