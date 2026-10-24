"""Fresh-process differential and structural tests of the opt-in rewrite.

Compare the same backend with the rewrite disabled/enabled, including raw BF16
bits. Admission is asserted independently of numerical agreement, so a silent
fallback cannot pass the positive tests.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest


def worker(destination):
    import jax
    import jax.numpy as jnp
    from jax import lax

    saved, metadata = {}, []
    rng = np.random.default_rng(824)
    x = rng.normal(size=(7, 9, 11)).astype(np.float32)
    # Ties, neighboring representable values, subnormals, signed zero,
    # infinities and NaNs (including noncanonical payloads).
    words = np.array([0, 0x80000000, 1, 0x007fffff, 0x00800000,
                      0x3f808000, 0x3f807fff, 0x3f808001, 0x3f818000,
                      0x7f7fffff, 0x7f800000, 0xff800000,
                      0x7fc01234, 0xffc01234, 0x7f801234], np.uint32)
    edge = np.resize(words.view(np.float32), x.shape).copy()

    def dynamic(a, i):
        return lax.dynamic_slice(a.astype(jnp.bfloat16), (i, 0, 0),
                                 (1, 9, 11), allow_negative_indices=False)

    def multiple(a, i):
        b = a.astype(jnp.bfloat16)
        return b[1:2], lax.dynamic_slice(b, (i, 0, 0), (1, 9, 11))

    def layout(a, i):
        a = jnp.transpose(a[::-1], (2, 0, 1))
        b = a.astype(jnp.bfloat16)
        return lax.dynamic_slice(b, (i, 1, 2), (2, 3, 4)), a[0]

    def escaped(a, i):
        b = a.astype(jnp.bfloat16)
        return lax.dynamic_slice(b, (i, 0, 0), (1, 9, 11)), b

    def reshape(a, i):
        b = a.astype(jnp.bfloat16).reshape(7, 99)
        return lax.dynamic_slice(b, (i, 0), (1, 99))

    def index_helper(a, i):
        return lax.dynamic_index_in_dim(a, i, axis=0, keepdims=False)

    @jax.jit
    def nested_index_helper(a, i):
        return index_helper(a, i)

    @jax.jit
    def arithmetic_helper(a, i):
        return lax.dynamic_index_in_dim(a + jnp.bfloat16(.125), i, axis=0, keepdims=False)

    @jax.jit
    def vector_helper(a, i):
        return lax.dynamic_index_in_dim(a, i[0], axis=0, keepdims=False)

    def called_multiple(a, i):
        b = a.astype(jnp.bfloat16)
        return index_helper(b, i), index_helper(b, i + 1)

    def aggregate_full(a, i):
        b = a.astype(jnp.bfloat16)
        return tuple(b[j:j+1] for j in range(7))

    def cross_region(a, i):
        b = a.astype(jnp.bfloat16)
        return lax.fori_loop(0, i,
            lambda n, v: v + lax.dynamic_slice(b, (n, 0, 0), (1, 9, 11)),
            jnp.zeros((1, 9, 11), jnp.bfloat16))

    layout_rng = np.random.default_rng(910)
    layout_x = (layout_rng.normal(size=(7, 128)) *
                np.exp2(layout_rng.integers(-30, 30, size=(7, 128)))).astype(np.float32)

    def strided_bf16_reduce(a, i):
        b = a.T.astype(jnp.bfloat16)[:a.shape[1] // 2]
        return b, lax.reduce(b, jnp.bfloat16(0), lax.add, (0,))

    @jax.jit
    def inside_function(a, i):
        return dynamic(a, i)

    @jax.jit
    def strided_callee(a):
        b = a.astype(jnp.bfloat16)[:a.shape[0] // 2]
        return b, lax.reduce(b, jnp.bfloat16(0), lax.add, (0,))

    def row_bf16_reduce(a, i):
        b = lax.dynamic_slice(a.astype(jnp.bfloat16), (i, 0), (1, 128),
                              allow_negative_indices=False)
        return b, lax.reduce(b, jnp.bfloat16(0), lax.add, (1,))

    cost_x = rng.normal(size=(10, 4)).astype(np.float32)
    def window(a, i, rows):
        return lax.dynamic_slice(a, (i, 0), (rows, 4), allow_negative_indices=False)

    @jax.jit
    def helper_three(a, i):
        return window(a, i, 3)

    @jax.jit
    def helper_nine(a, i):
        return window(a, i, 9)

    def fanout(a, i, rows):
        b = a.astype(jnp.bfloat16)
        return window(b, i, rows), window(b, i + 1, rows)

    def mixed(a, i, static_rows):
        b = a.astype(jnp.bfloat16)
        return b[:static_rows], helper_three(b, i)

    def direct_and_helper(a, i):
        b = a.astype(jnp.bfloat16)
        return window(b, i, 3), helper_three(b, i + 1)

    cases = [
        ('cost_near_full_dynamic', lambda a, i: window(a.astype(jnp.bfloat16), i, 9), cost_x, False),
        ('cost_small_dynamic', lambda a, i: window(a.astype(jnp.bfloat16), i, 1), cost_x, True),
        ('cost_below_boundary', lambda a, i: window(a.astype(jnp.bfloat16), i, 5), cost_x, True),
        ('cost_exact_boundary', lambda a, i: window(a.astype(jnp.bfloat16), i, 6), cost_x, False),
        ('cost_above_boundary', lambda a, i: window(a.astype(jnp.bfloat16), i, 7), cost_x, False),
        ('cost_static_near_full', lambda a, i: a.astype(jnp.bfloat16)[:9], cost_x, True),
        ('cost_fanout_small', lambda a, i: fanout(a, i, 2), cost_x, True),
        ('cost_fanout_boundary', lambda a, i: fanout(a, i, 3), cost_x, False),
        ('cost_fanout_large', lambda a, i: fanout(a, i, 4), cost_x, False),
        ('cost_helper_near_full', lambda a, i: helper_nine(a.astype(jnp.bfloat16), i), cost_x, False),
        ('cost_helper_small', lambda a, i: helper_three(a.astype(jnp.bfloat16), i), cost_x, True),
        ('cost_direct_helper_boundary', direct_and_helper, cost_x, False),
        ('cost_mixed_below', lambda a, i: mixed(a, i, 4), cost_x, True),
        ('cost_mixed_boundary', lambda a, i: mixed(a, i, 5), cost_x, False),
        ('cost_mixed_above', lambda a, i: mixed(a, i, 6), cost_x, False),
        ('dynamic', dynamic, x, True),
        ('row_bf16_reduce', row_bf16_reduce, layout_x, True),
        ('static_row_bf16_reduce', lambda a, i: (
            lax.reduce(a.astype(jnp.bfloat16)[1:4], jnp.bfloat16(0), lax.add, (0,)),
            lax.reduce(a.astype(jnp.bfloat16)[1:4], jnp.bfloat16(0), lax.add, (1,))), layout_x, True),
        ('static_transposed_bf16_reduce', strided_bf16_reduce, layout_x, False),
        ('callee_transposed_bf16_reduce', lambda a, i: strided_callee(a.T), layout_x, False),
        ('inside_function', lambda a, i: inside_function(a, i), x, True),
        ('barrier_row', lambda a, i: dynamic(lax.optimization_barrier(a), i), x, True),
        ('barrier_transposed', lambda a, i: strided_callee(lax.optimization_barrier(a.T)), layout_x, False),
        ('noncontiguous_window', lambda a, i: lax.dynamic_slice(a.astype(jnp.bfloat16),
            (i, i, 0), (2, 3, 11)), x, False),
        ('called', lambda a, i: index_helper(a.astype(jnp.bfloat16), i), x, True),
        ('called_multiple', called_multiple, x, True),
        ('shared_helper', lambda a, i: (index_helper(a.astype(jnp.bfloat16), i),
             index_helper(jnp.full(a.shape, .25, jnp.bfloat16), i)), x, True),
        ('helper_nested', lambda a, i: nested_index_helper(a.astype(jnp.bfloat16), i), x, False),
        ('helper_arithmetic', lambda a, i: arithmetic_helper(a.astype(jnp.bfloat16), i), x, False),
        ('helper_vector', lambda a, i: vector_helper(a.astype(jnp.bfloat16), i.reshape(1)), x, False),
        ('edges', dynamic, edge, True),
        ('static_contiguous', lambda a, i: a.astype(jnp.bfloat16)[1:3], x, True),
        ('static_strided', lambda a, i: a.astype(jnp.bfloat16)[1:5:2, ::2, 1:8:3], x, False),
        ('multiple', multiple, x, True),
        ('layout', layout, x, False),
        ('layout_dot', lambda a, i: lax.dynamic_slice(
            jnp.transpose(a, (1, 0, 2)).astype(jnp.bfloat16),
            (i, 1, 2), (2, 3, 4)).reshape(6, 4) @
            jnp.asarray(rng.normal(size=(4, 13)).astype(np.float32), jnp.bfloat16), x, False),
        ('two_dynamic_axes', lambda a, i: lax.dynamic_slice(a.astype(jnp.bfloat16),
            (i, i, 0), (1, 3, 11), allow_negative_indices=False), x, True),
        ('other_shape', lambda a, i: lax.dynamic_slice(a.astype(jnp.bfloat16), (i, 0), (3, 5)),
         rng.normal(size=(13, 5)).astype(np.float32), True),
        ('escaped', escaped, x, False),
        ('cross_region', cross_region, x, False),
        ('empty', lambda a, i: a.astype(jnp.bfloat16)[:, :3],
         np.empty((0, 7), np.float32), False),
        ('dynamic_loop', lambda a, i: lax.fori_loop(0, i,
            lambda n, v: v + lax.dynamic_slice(a.astype(jnp.bfloat16),
                (n, 0, 0), (1, 9, 11)), jnp.zeros((1, 9, 11), jnp.bfloat16)), x, True),
        ('no_reduction', lambda a, i: a.astype(jnp.bfloat16)[:, :, :], x, False),
        ('aggregate_full', aggregate_full, x, False),
        ('reshape', reshape, x, False),
        ('fp16', lambda a, i: a.astype(jnp.float16)[1:2], x, False),
        ('bf16_f32', lambda a, i: a.astype(jnp.float32)[1:2], x.astype(jnp.bfloat16), False),
    ]
    for name, fn, a, admitted in cases:
        print('FBC_SLICE_CASE ' + name, file=sys.stderr, flush=True)
        jax.clear_caches()  # admission must be observed separately for every fixture
        compiled = jax.jit(fn).lower(a, np.int32(0)).compile()
        # The backend's OptimizedProgram contains the transformed StableHLO.
        (destination.parent / (name + '-optimized.txt')).write_text(compiled.as_text())
        for index, i in enumerate([-100, -1, 0, 3, 6, 100]):
            for leaf, value in enumerate(jax.tree_util.tree_leaves(compiled(a, np.int32(i)))):
                if value.dtype == jnp.bfloat16:
                    value = lax.bitcast_convert_type(value, jnp.uint16)
                saved[f'{name}_{index}_{leaf}'] = np.asarray(value)
        metadata.append(dict(name=name, admitted=admitted))

    print('FBC_SLICE_CASE gradients', file=sys.stderr, flush=True)
    def loss(a):
        def body(i, acc):
            y = jax.checkpoint(dynamic)(a, i).astype(jnp.float32)
            return acc + jnp.sum(jnp.tanh(y * .03))
        return lax.fori_loop(0, 7, body, jnp.float32(0))
    direct_grad = jax.jit(jax.value_and_grad(lambda a, i:
        jnp.sum(jnp.tanh(jax.checkpoint(dynamic)(a, i).astype(jnp.float32) * .03))))
    for index, i in enumerate([-100, 0, 3, 100]):
        for n, v in enumerate(jax.tree_util.tree_leaves(direct_grad(x, np.int32(i)))):
            saved[f'direct_gradient_{index}_{n}'] = np.asarray(v)
    called_grad = jax.jit(jax.value_and_grad(lambda a, i:
        jnp.sum(jnp.tanh(jax.checkpoint(index_helper)(a.astype(jnp.bfloat16), i).astype(jnp.float32) * .03))))
    for index, i in enumerate([-100, 0, 3, 100]):
        for n, v in enumerate(jax.tree_util.tree_leaves(called_grad(x, np.int32(i)))):
            saved[f'called_gradient_{index}_{n}'] = np.asarray(v)
    grad = jax.jit(jax.value_and_grad(loss))
    for i, a in enumerate([x, x * .7 + .01]):
        for n, v in enumerate(jax.tree_util.tree_leaves(grad(a))):
            saved[f'gradient_{i}_{n}'] = np.asarray(v)

    print('FBC_SLICE_CASE donation', file=sys.stderr, flush=True)
    donate = jax.jit(lambda a, i: (dynamic(a, i), a + jnp.float32(1)), donate_argnums=(0,))
    retained = []
    for i in range(12):
        a = jax.device_put(x * (i + 1))
        result, updated = donate(a, np.int32(i % 7))
        np.testing.assert_array_equal(np.asarray(updated), x * (i + 1) + 1)
        assert a.is_deleted()
        retained.append(result)
    for i, value in enumerate(retained):
        saved[f'donated_{i}'] = np.asarray(lax.bitcast_convert_type(value, jnp.uint16))
    np.savez(destination, **saved)
    destination.with_suffix('.json').write_text(json.dumps(metadata))


@pytest.fixture(scope='module')
def comparisons(tmp_path_factory):
    if sys.platform != 'darwin':
        pytest.skip('requires the native Metal development backend')
    directory = tmp_path_factory.mktemp('slice-before-convert')
    outputs = []
    for mode in ['0', '1', 'unset']:
        arm = directory / mode
        arm.mkdir()
        env = dict(os.environ, JAX_PLATFORMS='metal', METALJAX_DEBUG='1',
                   METALJAX_SLICE_BEFORE_CONVERT=mode, METALJAX_MATMUL_PRECISION='high')
        if mode == 'unset': env.pop('METALJAX_SLICE_BEFORE_CONVERT', None)
        path = arm / 'arrays.npz'
        p = subprocess.run([sys.executable, __file__, '--worker', str(path)],
                           env=env, capture_output=True, text=True, timeout=180)
        (arm / 'worker.log').write_text(p.stdout + p.stderr)
        assert p.returncode == 0, p.stderr[-8000:]
        assert 'compiled while body failed' not in p.stderr
        assert 'chunked loop failed' not in p.stderr
        outputs.append((path, p.stderr))
    return outputs


def test_raw_bits_values_gradients_and_donated_lifetimes(comparisons):
    with np.load(comparisons[0][0]) as a, np.load(comparisons[1][0]) as b:
        assert a.files == b.files
        for key in a.files:
            assert a[key].shape == b[key].shape and a[key].dtype == b[key].dtype, key
            assert a[key].tobytes() == b[key].tobytes(), key


def test_positive_and_negative_admission(comparisons):
    metadata = json.loads(comparisons[1][0].with_suffix('.json').read_text())
    segments = dict(re.findall(r'FBC_SLICE_CASE (\S+)\n(.*?)(?=FBC_SLICE_CASE |\Z)',
                               comparisons[1][1], re.S))
    for row in metadata:
        counts = re.findall(r'slice-before-convert: conversions=(\d+)', segments[row['name']])
        assert counts, row['name']
        assert (sum(map(int, counts)) > 0) == row['admitted'], (row, segments[row['name']])
    assert sum(map(int, re.findall(r'slice-before-convert: conversions=(\d+)', segments['gradients']))) > 0
    assert sum(map(int, re.findall(r'helpers=(\d+)', segments['called']))) > 0
    assert sum(map(int, re.findall(r'helpers=(\d+)', segments['shared_helper']))) > 0
    assert 'slice-before-convert:' not in comparisons[0][1]


@pytest.mark.parametrize('budget', ['METALJAX_MEM_BUDGET_MB', 'METALJAX_MEM_SYS_MB'])
def test_governor_still_refuses_with_rewrite(budget):
    code = """
import jax, jax.numpy as jnp, numpy as np
try:
    x = jax.device_put(np.arange(1 << 20, dtype=np.float32).reshape(16, 65536))
    out = jax.jit(lambda a: a.astype(jnp.bfloat16)[1:2])(x)
    np.asarray(out)
except Exception as e:
    print(type(e).__name__ + ': ' + str(e))
else:
    raise AssertionError('governor admitted an impossible budget')
"""
    for mode in ['0', '1']:
        env = dict(os.environ, JAX_PLATFORMS='metal', METALJAX_SLICE_BEFORE_CONVERT=mode,
                   METALJAX_MEM_STALL_MS='0', METALJAX_MEM_SAMPLE_US='0')
        env[budget] = '1'
        result = subprocess.run([sys.executable, '-c', code], env=env,
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        assert 'RESOURCE_EXHAUSTED' in result.stdout, result.stdout + result.stderr
        assert budget in result.stdout, result.stdout


if __name__ == '__main__':
    worker(Path(sys.argv[2]))


def test_unset_default_is_enabled_and_exact(comparisons):
    with np.load(comparisons[0][0]) as off, np.load(comparisons[2][0]) as default:
        assert off.files == default.files
        for key in off.files:
            assert off[key].dtype == default[key].dtype and off[key].shape == default[key].shape
            assert off[key].tobytes() == default[key].tobytes(), key
    # Default and explicit-on must admit exactly the same complete case census.
    for index in [1, 2]:
        rows = re.findall(r'slice-before-convert: conversions=(\d+) slices=(\d+) helpers=(\d+)', comparisons[index][1])
        assert rows
        if index == 1: enabled = rows
        else: assert rows == enabled
