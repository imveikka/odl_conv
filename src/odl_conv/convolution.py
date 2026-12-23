from numbers import Number, Real

import numpy as np
import scipy.fft
import odl
from odl import Operator

from .kernels import Kernel, _check_space


class Convolution(Operator):
    """
    Convolution with a fixed kernel on a uniformly discretized space.

    Computes ``(k * f)(x) = int k(x - y) f(y) dy`` by multiplying with the
    kernel's continuous Fourier transform on a padded grid. Non-periodic axes
    are padded according to ``pad_mode`` by the kernel's `Kernel.radius`;
    periodic axes are not padded.

    Sums and real scalar multiples of convolutions on the same space with the
    same ``pad_mode`` are fused into one convolution with the combined kernel
    (one FFT pair).

    Parameters
    ----------
    space : DiscretizedSpace (uniform)
        Domain and range of the operator.
    kernel : Kernel
        The convolution kernel.
    pad_mode : str or Sequence of str (default=``'zero'``)
        Boundary condition, a single mode or one per axis:

        ``'zero'``: Extend with zeros.

        ``'order0'``: Extend constantly with the outmost values.

        ``'periodic'``: Repeat the space in order.

        ``'symmetric'``: Reflect at the boundaries, doubling the outmost
        values (half-sample mirror; as ``odl.Gradient``).

        ``'reflect'``: Reflect at the boundaries, not doubling the outmost
        values (whole-sample mirror).

    Notes
    -----
    The output is defined on the same grid as the input ("same"-size
    filtering, boundaries extended by ``pad_mode``). Operations that need a
    larger output, such as full cross-correlation over all shifts, are not
    covered.

    Padding with a constant ``p`` instead of zeros is the affine map
    ``C0(x - p) + p * k_hat(0)``, where ``C0`` uses ``'zero'`` padding and
    ``k_hat(0)`` is the kernel's integral (the zero-frequency value of its
    spectrum).
    """

    def __init__(self, space, kernel, pad_mode='zero'):
        _check_space(space)
        if not isinstance(kernel, Kernel):
            raise TypeError(f'kernel must be a Kernel, got {kernel!r}')
        super().__init__(space, space, linear=True)

        d = space.ndim
        pad_mode = ((pad_mode,) * d if isinstance(pad_mode, str)
                    else tuple(pad_mode))
        if len(pad_mode) != d:
            raise ValueError(f'expected {d} pad modes, got {len(pad_mode)}')
        self.kernel, self.pad_mode = kernel, pad_mode

        radius = np.broadcast_to(kernel.radius(space), (d,))
        indices, crop = [], []
        for n, h, r, m in zip(space.shape, space.cell_sides, radius, pad_mode):
            if m == 'periodic':
                left, L = 0, n                      # exact, no padding needed
            else:
                left = int(np.ceil(r / h - 1e-9))
                L = scipy.fft.next_fast_len(n + 2 * left, real=True)
            indices.append(_index_map(np.arange(-left, L - left), n, m))
            crop.append(slice(left, left + n))
        self._crop = tuple(crop)
        self._padded_shape = tuple(len(i) for i in indices)

        # spectrum on the padded grid (uniform by construction)
        padded = odl.uniform_discr(np.zeros(d),
                                   np.multiply(self._padded_shape,
                                               space.cell_sides),
                                   self._padded_shape)
        H = kernel(padded)
        if space.dtype_identifier in ('float32', 'complex64'):
            H = H.astype(np.complex64)

        xp, dev = space.array_namespace, space.device
        self._xp = xp
        self._indices = [xp.asarray(i, device=dev) for i in indices]
        self._zero_axes = [bool(np.any(i == n)) for i, n in
                           zip(indices, space.shape)]
        self._plans = [xp.asarray(_padding_plan(i, n), device=dev)
                       for i, n in zip(indices, space.shape)]
        self.transfer = xp.asarray(H, device=dev)

    # --- fusion -------------------------------------------------------------

    def _fusable(self, other):
        return (isinstance(other, Convolution) and other.domain == self.domain
                and other.pad_mode == self.pad_mode)

    def __add__(self, other):
        if self._fusable(other):
            return Convolution(self.domain, self.kernel + other.kernel,
                               self.pad_mode)
        if isinstance(other, Number) and other == 0:
            return self
        return super().__add__(other)

    def __rmul__(self, c):
        if isinstance(c, Real):
            return Convolution(self.domain, c * self.kernel, self.pad_mode)
        return super().__rmul__(c)

    # --- evaluation ---------------------------------------------------------

    def _call(self, x):
        a = _pad(x.asarray(), self._indices, self._zero_axes, self._xp)
        return _fourier_filter(a, self.transfer, self._xp)[self._crop]

    @property
    def adjoint(self):
        return ConvolutionAdjoint(self)


class ConvolutionAdjoint(Operator):
    """
    Adjoint of `Convolution`: zero-embed into the padded grid, filter with the
    conjugate transfer function (correlation), and fold the padding back.
    Zero-padded entries are discarded.

    Parameters
    ----------
    conv : Convolution
        The forward operator this is the adjoint of.
    """

    def __init__(self, conv):
        self.conv = conv
        super().__init__(conv.range, conv.domain, linear=True)

    def _call(self, y):
        c, xp = self.conv, self.conv._xp
        y = y.asarray()
        yp = xp.zeros(c._padded_shape, dtype=y.dtype, device=self.range.device)
        yp[c._crop] = y
        full = _fourier_filter(yp, xp.conj(c.transfer), xp)
        return _fold(full, c._plans, xp)

    @property
    def adjoint(self):
        return self.conv


def _padding_plan(idx, n):
    """For an index map ``idx`` (padded position -> source node in [0, n), or
    ``n`` for a zero), return ``src`` of shape (n, m): the padded positions
    that land on each node, filled up with ``len(idx)`` (points at an
    appended zero). Zero-padded positions land on no node."""
    idx = np.asarray(idx)
    L = len(idx)
    order = np.argsort(idx, kind='stable')
    counts = np.bincount(idx, minlength=n + 1)[:n]
    m = max(int(counts.max()), 1)
    src = np.full((n, m), L, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for j in range(m):
        has = counts > j
        src[has, j] = order[starts[has] + j]
    return src


def _pad(x, indices, zero_axes, xp):
    """Gather along each axis with precomputed index maps; index ``n`` reads
    an appended zero (zero padding)."""
    for axis, (idx, zero) in enumerate(zip(indices, zero_axes)):
        if zero:
            shape = list(x.shape)
            shape[axis] = 1
            x = xp.concat([x, xp.zeros(tuple(shape), dtype=x.dtype,
                                       device=x.device)],
                          axis=axis)
        x = xp.take(x, idx, axis=axis)
    return x


def _fold(y, plans, xp):
    """Adjoint of `_pad`: sum every padded entry onto its source node."""
    for axis, src in enumerate(plans):
        n, m = src.shape
        y = xp.moveaxis(y, axis, -1)
        zero = xp.zeros(y.shape[:-1] + (1,), dtype=y.dtype, device=y.device)
        g = xp.take(xp.concat([y, zero], axis=-1),
                    xp.reshape(src, (-1,)), axis=-1)
        y = xp.sum(xp.reshape(g, y.shape[:-1] + (n, m)), axis=-1)
        y = xp.moveaxis(y, -1, axis)
    return y


def _fourier_filter(a, H, xp):
    """Real circular convolution of ``a`` with transfer function ``H``."""
    axes = tuple(range(a.ndim))
    return xp.fft.irfftn(xp.fft.rfftn(a, axes=axes) * H, s=a.shape, axes=axes)


def _index_map(i, n, pad_mode='order0'):
    """
    Map indices to valid indices w.r.t. the boundary condition.
    """
    i = np.asarray(i)
    match pad_mode:
        case 'zero':
            j = np.where((i >= 0) & (i < n), i, n)
        case 'order0':
            j = np.clip(i, 0, n - 1)
        case 'periodic':
            j = np.mod(i, n)
        case 'symmetric':                      # half-sample: edge repeated
            j = np.mod(i, 2 * n)
            j = np.where(j < n, j, 2 * n - 1 - j)
        case 'reflect':                        # whole-sample: edge not repeated
            if n == 1:
                j = np.zeros_like(i)
            else:
                p = 2 * n - 2
                j = np.mod(i, p)
                j = np.where(j < n, j, p - j)
        case _:
            raise ValueError(f'Unknown pad mode {pad_mode!r}.')
    return j
