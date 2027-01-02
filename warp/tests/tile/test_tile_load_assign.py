# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests tile element assignment.

Covers one- through four-dimensional writes into local tiles with 1024-thread
blocks, plus 64-thread overwrite-after-read forward and backward regressions.
"""

import unittest

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *

wp.set_module_options({"enable_backward": False})

TILE_SIZE = 4


@wp.kernel
def tile_assign_1d_kernel(input: wp.array1d[float], output: wp.array1d[float]):
    i = wp.tid()

    t = wp.tile_zeros(shape=(TILE_SIZE,), dtype=float)

    # assign to tile
    t[i] = input[i] * 2.0

    output[i] = t[i]


@wp.kernel
def tile_assign_2d_kernel(input: wp.array2d[float], output: wp.array2d[float]):
    i, j = wp.tid()

    t = wp.tile_zeros(shape=(TILE_SIZE, TILE_SIZE), dtype=float)

    # assign to tile
    t[i, j] = input[i, j] * 2.0

    output[i, j] = t[i, j]


@wp.kernel
def tile_assign_3d_kernel(input: wp.array3d[float], output: wp.array3d[float]):
    i, j, k = wp.tid()

    t = wp.tile_zeros(shape=(TILE_SIZE, TILE_SIZE, TILE_SIZE), dtype=float)

    # assign to tile
    t[i, j, k] = input[i, j, k] * 2.0

    output[i, j, k] = t[i, j, k]


@wp.kernel
def tile_assign_4d_kernel(input: wp.array4d[float], output: wp.array4d[float]):
    i, j, k, l = wp.tid()

    t = wp.tile_zeros(shape=(TILE_SIZE, TILE_SIZE, TILE_SIZE, TILE_SIZE), dtype=float)

    # assign to tile
    t[i, j, k, l] = input[i, j, k, l] * 2.0

    output[i, j, k, l] = t[i, j, k, l]


def test_tile_assign(kernel, ndim):
    shape = (TILE_SIZE,) * ndim

    def test_run(test, device):
        rng = np.random.default_rng(42)

        input = wp.array(rng.random(shape), dtype=float, requires_grad=True, device=device)
        output = wp.zeros_like(input)

        wp.launch(
            kernel,
            dim=shape,
            inputs=[input, output],
            block_dim=1024,
            device=device,
        )

        assert_np_equal(output.numpy(), input.numpy() * 2.0)

    return test_run


# Isolated modules for block_dim=64 overwrite-after-read tests so existing
# 1024-thread kernels in this file are not recompiled.
OVERWRITE_TILE = 32
OVERWRITE_ITERS = 4
OVERWRITE_BLOCK_DIM = 64
ADJ_WARP_OFFSET = OVERWRITE_BLOCK_DIM // 2
ADJ_DELAY_ITERS = 2000

wp.get_module("test_tile_load_assign_overwrite_fwd").options["enable_backward"] = False


def make_overwrite_inputs(seed: int = 0):
    """Return small integer tile data and odd-row delay counts for WAR tests."""
    rng = np.random.default_rng(seed)
    Y = rng.integers(0, 8, size=(OVERWRITE_TILE, OVERWRITE_TILE)).astype(np.float32)
    work = np.zeros((OVERWRITE_TILE, OVERWRITE_TILE), dtype=np.float32)
    work[1::2] = 2000.0
    return Y, work


@wp.func
def overwrite_delay(n: float) -> float:
    s = float(0.0)
    for _ in range(int(n)):
        s = s * 0.5 + 1.0
    return wp.where(s > 1.0e30, 1.0, 0.0)


@wp.func
def overwrite_delay_vec3(n: float) -> wp.vec3:
    d = overwrite_delay(n)
    return wp.vec3(d, d, d)


@wp.kernel(module="test_tile_load_assign_overwrite_fwd")
def tile_element_assign_after_read_kernel(
    Y: wp.array2d[float],
    work: wp.array2d[float],
    out: wp.array3d[float],
):
    block_idx, lane = wp.tid()
    y = wp.tile_load(Y, shape=(OVERWRITE_TILE, OVERWRITE_TILE), storage="shared")
    w = wp.tile_load(work, shape=(OVERWRITE_TILE, OVERWRITE_TILE))
    acc = wp.tile_zeros(shape=(OVERWRITE_TILE, OVERWRITE_TILE), dtype=float)
    # Each lane writes a distinct slot: warp 0 writes row 1 (read by delayed warp 1),
    # warp 1 writes row 0 (read by warp 0), avoiding concurrent stores to one address.
    dst_row = 1 - (lane // OVERWRITE_TILE)
    dst_col = lane % OVERWRITE_TILE
    for it in range(OVERWRITE_ITERS):
        acc += wp.tile_map(overwrite_delay, w)
        acc += y
        y[dst_row, dst_col] = float(it + 100)
    wp.tile_store(out[block_idx], acc)


@wp.kernel(module="test_tile_load_assign_overwrite_fwd")
def tile_vec_element_assign_after_read_kernel(
    Y: wp.array2d[wp.vec3],
    work: wp.array2d[float],
    out: wp.array3d[wp.vec3],
):
    block_idx, lane = wp.tid()
    y = wp.tile_load(Y, shape=(OVERWRITE_TILE, OVERWRITE_TILE), storage="shared")
    w = wp.tile_load(work, shape=(OVERWRITE_TILE, OVERWRITE_TILE))
    acc = wp.tile_zeros(shape=(OVERWRITE_TILE, OVERWRITE_TILE), dtype=wp.vec3)
    dst_row = 1 - (lane // OVERWRITE_TILE)
    dst_col = lane % OVERWRITE_TILE
    for it in range(OVERWRITE_ITERS):
        acc += wp.tile_map(overwrite_delay_vec3, w)
        acc += y
        y[dst_row, dst_col][2] = float(it + 100)
    wp.tile_store(out[block_idx], acc)


@wp.kernel(module="test_tile_load_assign_overwrite_bwd")
def tile_element_adj_assign_after_read_kernel(
    src: wp.array[wp.float32],
    inc: wp.array[wp.float32],
    delay: wp.array[wp.float32],
    out: wp.array[wp.float32],
):
    i = wp.tid()
    t = wp.tile_zeros(shape=OVERWRITE_BLOCK_DIM, dtype=wp.float32)

    j = (i + ADJ_WARP_OFFSET) % OVERWRITE_BLOCK_DIM
    t[j] = src[i]
    t[i] += inc[i]

    # Delay warp 1 after t[i] += inc[i] in forward so in backward warp 1 is
    # delayed before reading t.grad(i) while warp 0 clears t.grad(j).
    scale = float(1.0)
    if i >= ADJ_WARP_OFFSET:
        for _ in range(ADJ_DELAY_ITERS):
            scale = scale * (float(1.0) + delay[0])

    wp.atomic_add(out, i, scale - float(1.0))
    wp.tile_atomic_add(out, t, offset=(0,))


def test_tile_element_assign_after_read(test, device):
    """Finish reading a shared tile before element assignment overwrites it."""
    is_cuda = wp.get_device(device).is_cuda
    cooperative = is_cuda or wp.config.enable_cpu_blocks
    num_blocks = 256 if is_cuda else 4
    lanes = OVERWRITE_BLOCK_DIM if cooperative else 1
    Y, work = make_overwrite_inputs()

    expected = OVERWRITE_ITERS * Y
    if cooperative:
        expected[:2, :] = Y[:2, :] + 100 + 101 + 102
    else:
        expected[1, 0] = Y[1, 0] + 100 + 101 + 102
    expected_bcast = np.broadcast_to(expected, (num_blocks, OVERWRITE_TILE, OVERWRITE_TILE))

    work_wp = wp.array(work, device=device)

    with test.subTest(dtype="float32"):
        out = wp.zeros((num_blocks, OVERWRITE_TILE, OVERWRITE_TILE), dtype=float, device=device)
        wp.launch(
            tile_element_assign_after_read_kernel,
            dim=(num_blocks, lanes),
            inputs=[wp.array(Y, device=device), work_wp],
            outputs=[out],
            block_dim=OVERWRITE_BLOCK_DIM,
            device=device,
        )
        np.testing.assert_array_equal(out.numpy(), expected_bcast)

    with test.subTest(dtype="vec3_component"):
        Y_vec = np.stack([Y, Y + 1.0, Y + 2.0], axis=-1).astype(np.float32)
        expected_vec = OVERWRITE_ITERS * Y_vec
        if cooperative:
            expected_vec[:2, :, 2] = Y_vec[:2, :, 2] + 100 + 101 + 102
        else:
            expected_vec[1, 0, 2] = Y_vec[1, 0, 2] + 100 + 101 + 102
        expected_vec_bcast = np.broadcast_to(expected_vec, (num_blocks, OVERWRITE_TILE, OVERWRITE_TILE, 3))

        out_vec = wp.zeros((num_blocks, OVERWRITE_TILE, OVERWRITE_TILE), dtype=wp.vec3, device=device)
        wp.launch(
            tile_vec_element_assign_after_read_kernel,
            dim=(num_blocks, lanes),
            inputs=[wp.array(Y_vec, dtype=wp.vec3, device=device), work_wp],
            outputs=[out_vec],
            block_dim=OVERWRITE_BLOCK_DIM,
            device=device,
        )
        np.testing.assert_array_equal(out_vec.numpy(), expected_vec_bcast)


def test_tile_element_adj_assign_after_read(test, device):
    """Finish reading shared tile gradients before element-assign adjoint clears them."""
    src_np = np.arange(100, 100 + OVERWRITE_BLOCK_DIM, dtype=np.float32)
    inc_np = np.arange(1, 1 + OVERWRITE_BLOCK_DIM, dtype=np.float32)
    expected_out = np.roll(src_np, ADJ_WARP_OFFSET) + inc_np
    expected_grad = np.ones(OVERWRITE_BLOCK_DIM, dtype=np.float32)

    src = wp.array(src_np, dtype=wp.float32, requires_grad=True, device=device)
    inc = wp.array(inc_np, dtype=wp.float32, requires_grad=True, device=device)
    delay = wp.zeros(1, dtype=wp.float32, requires_grad=True, device=device)
    out = wp.zeros(OVERWRITE_BLOCK_DIM, dtype=wp.float32, requires_grad=True, device=device)

    tape = wp.Tape()
    with tape:
        wp.launch(
            tile_element_adj_assign_after_read_kernel,
            dim=OVERWRITE_BLOCK_DIM,
            inputs=[src, inc, delay],
            outputs=[out],
            block_dim=OVERWRITE_BLOCK_DIM,
            device=device,
        )

    np.testing.assert_array_equal(out.numpy(), expected_out)

    out.grad = wp.ones(OVERWRITE_BLOCK_DIM, dtype=wp.float32, device=device)
    tape.backward()

    np.testing.assert_array_equal(inc.grad.numpy(), expected_grad)
    np.testing.assert_array_equal(src.grad.numpy(), expected_grad)


devices = get_test_devices()


class TestTileLoadAssign(unittest.TestCase):
    pass


add_function_test(
    TestTileLoadAssign,
    "test_tile_assign_2d_cpu_blocks",
    test_tile_assign(tile_assign_2d_kernel, 2),
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileLoadAssign,
    "test_tile_assign_1d",
    test_tile_assign(tile_assign_1d_kernel, 1),
    devices=devices,
)
add_function_test(
    TestTileLoadAssign,
    "test_tile_assign_2d",
    test_tile_assign(tile_assign_2d_kernel, 2),
    devices=devices,
)
add_function_test(
    TestTileLoadAssign,
    "test_tile_assign_3d",
    test_tile_assign(tile_assign_3d_kernel, 3),
    devices=devices,
)
add_function_test(
    TestTileLoadAssign,
    "test_tile_assign_4d",
    test_tile_assign(tile_assign_4d_kernel, 4),
    devices=devices,
)


add_function_test(
    TestTileLoadAssign,
    "test_tile_element_assign_after_read_cpu_blocks",
    test_tile_element_assign_after_read,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileLoadAssign,
    "test_tile_element_assign_after_read",
    test_tile_element_assign_after_read,
    devices=devices,
)
add_function_test(
    TestTileLoadAssign,
    "test_tile_element_adj_assign_after_read_cpu_blocks",
    test_tile_element_adj_assign_after_read,
    devices=get_cpu_test_devices(),
    enable_cpu_blocks=True,
)
add_function_test(
    TestTileLoadAssign,
    "test_tile_element_adj_assign_after_read",
    test_tile_element_adj_assign_after_read,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
