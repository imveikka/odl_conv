from functools import reduce
from numbers import Real, Integral

import numpy as np
import scipy.fft
import odl


class Kernel:
    """
    Real convolution kernel, centered at x = 0, defined by its continuous
    Fourier transform ``k_hat(w) = int k(x) exp(-i w.x) dx``.

    Subclasses implement `_spectrum` and `_radius`; the public `__call__`
    and `radius` validate the space first. Kernels form an algebra
    that acts pointwise on the spectra:

    - ``K1 + K2``, ``K1 - K2``: sum of spectra (sum of kernels);
    - ``c * K``: scaled spectrum;
    - ``K + c``: adds ``c`` times the identity kernel (spectrum ``c``);
    - ``K1 * K2``: product of spectra (the kernels convolved with each other);
    - ``K1 / K2``, ``c / K``: quotient of spectra (deconvolution); the
      denominator's spectrum must be real and positive;
    - ``abs(K)``: magnitude of the spectrum (a real, symmetric kernel);
    - ``K.conj``: conjugate spectrum, i.e. the reflected kernel ``k(-x)``.

    `Convolution` fuses operator sums and scalar multiples through this algebra.
    """

    def __call__(self, space):
        """
        Spectrum on the DFT grid of ``space`` (NumPy, host).

        Parameters
        ----------
        space : DiscretizedSpace (uniform)
            Grid on which the spectrum is evaluated; `Convolution` passes its
            padded grid. Only its shape and spacing are used.

        Returns
        -------
        H : numpy.ndarray, complex
            Shape ``space.shape[:-1] + (space.shape[-1] // 2 + 1,)`` (the
            ``rfftn`` grid), with Nyquist bins made consistent with a real
            kernel.
        """
        return self._spectrum(_check_space(space))

    def radius(self, space):
        """Physical reach of the kernel per axis of ``space`` (for padding)."""
        return self._radius(_check_space(space))

    def _spectrum(self, space):
        """Spectrum on a validated uniform ``space``; implemented by subclasses."""
        raise NotImplementedError

    def _radius(self, space):
        """Reach on a validated uniform ``space``; implemented by subclasses."""
        raise NotImplementedError

    def conj(self):
        """Conjugate spectrum, i.e. the reflected kernel ``k(-x)``."""
        return Conjugate(self)

    @staticmethod
    def _as_kernel(other):
        """Kernels stay kernels; real scalars become ``c * Identity()``."""
        if isinstance(other, Kernel):
            return other
        if isinstance(other, Real):
            return Scaled(other, Identity())
        return None

    def __add__(self, other):
        other = self._as_kernel(other)
        return NotImplemented if other is None else Sum(self, other)

    __radd__ = __add__

    def __neg__(self):
        return Scaled(-1, self)

    def __sub__(self, other):
        other = self._as_kernel(other)
        return NotImplemented if other is None else Sum(self, -other)

    def __rsub__(self, other):
        other = self._as_kernel(other)
        return NotImplemented if other is None else Sum(other, -self)

    def __mul__(self, other):
        if isinstance(other, Real):
            return Scaled(other, self)
        if isinstance(other, Kernel):
            return Product(self, other)
        return NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Real):
            return Scaled(1 / other, self)
        if isinstance(other, Kernel):
            return Quotient(self, other)
        return NotImplemented

    def __rtruediv__(self, other):
        other = self._as_kernel(other)
        return NotImplemented if other is None else Quotient(other, self)

    def __pow__(self, n):
        if isinstance(n, Integral):
            n = int(n)
            if n > 0:
                return Product(*([self] * n))
            elif n == 0:
                return Identity()
            else:
                return Quotient(Identity(), self ** (-n))
        return NotImplemented

    def __abs__(self):
        return Absolute(self)


class Identity(Kernel):
    """
    Identity (Dirac delta): spectrum 1, no reach.
    Convolution with it is the identity operator.
    """

    def _spectrum(self, space):
        shape = space.shape
        return np.ones(shape[:-1] + (shape[-1] // 2 + 1,), dtype=complex)

    def _radius(self, space):
        return np.zeros(space.ndim)

    def __repr__(self):
        return 'Identity()'


class Scaled(Kernel):
    """Real multiple of a kernel."""

    def __init__(self, c, kernel):
        if isinstance(kernel, Scaled):
            c, kernel = c * kernel.c, kernel.kernel
        self.c, self.kernel = float(c), kernel

    def _spectrum(self, space):
        return self.c * self.kernel(space)

    def _radius(self, space):
        return self.kernel.radius(space)

    def __repr__(self):
        return f'{self.c!r} * {self.kernel!r}'


class Sum(Kernel):
    """Sum of kernels: sum of spectra. Reach: the largest of the terms."""

    def __init__(self, *kernels):
        flat = []
        for k in kernels:
            flat.extend(k.kernels if isinstance(k, Sum) else [k])
        self.kernels = tuple(flat)

    def _spectrum(self, space):
        return sum(k(space) for k in self.kernels)

    def _radius(self, space):
        return np.max([k.radius(space) for k in self.kernels], axis=0)

    def __repr__(self):
        return '(' + ' + '.join(repr(k) for k in self.kernels) + ')'


class Product(Kernel):
    """
    Product of spectra, i.e. the kernels convolved with each other.
    Reach: the sum of the factors' reaches (supports add under convolution).
    """

    def __init__(self, *kernels):
        flat = []
        for k in kernels:
            flat.extend(k.kernels if isinstance(k, Product) else [k])
        self.kernels = tuple(flat)

    def _spectrum(self, space):
        return reduce(np.multiply, (k(space) for k in self.kernels))

    def _radius(self, space):
        return np.sum([k.radius(space) for k in self.kernels], axis=0)

    def __repr__(self):
        return '(' + ' * '.join(repr(k) for k in self.kernels) + ')'


class Quotient(Kernel):
    """
    Quotient of spectra (deconvolution of ``numerator`` by ``denominator``).

    Defined only if the denominator's spectrum is real and strictly positive
    on the frequency grid (e.g. ``abs(K) + eps``); otherwise building
    the convolution raises a ``ValueError``.

    Parameters
    ----------
    numerator, denominator : Kernel
    rtol : float (default=1e-12)
        Imaginary parts up to ``rtol * max|denominator|`` count as round-off.
    """

    def __init__(self, numerator, denominator, rtol=1e-12):
        self.numerator, self.denominator, self.rtol = numerator, denominator, rtol

    def _spectrum(self, space):
        den = self.denominator(space)
        scale = np.abs(den).max()
        if np.abs(den.imag).max() > self.rtol * scale:
            raise ValueError('denominator spectrum is not real; division is '
                             'only defined for real, positive spectra')
        den = den.real
        if np.any(den <= 0):
            raise ValueError('denominator spectrum is not strictly positive '
                             f'(min {den.min():.3g}).')
        return self.numerator(space) / den

    def _radius(self, space):
        return self.numerator.radius(space) + self.denominator.radius(space)

    def __repr__(self):
        return f'({self.numerator!r} / {self.denominator!r})'


class Absolute(Kernel):
    """Magnitude of a kernel's spectrum, ``|k_hat(w)|``."""

    def __init__(self, kernel):
        self.kernel = kernel

    def _spectrum(self, space):
        return np.abs(self.kernel(space)).astype(complex)

    def _radius(self, space):
        return self.kernel.radius(space)

    def __repr__(self):
        return f'abs({self.kernel!r})'


class Conjugate(Kernel):
    """Conjugate of a kernel's spectrum, ``conj(k_hat(w))``."""

    def __init__(self, kernel):
        self.kernel = kernel

    def _spectrum(self, space):
        return np.conj(self.kernel(space))

    def _radius(self, space):
        return self.kernel.radius(space)

    def conj(self):
        return self.kernel

    def __repr__(self):
        return f'{self.kernel!r}.conj'


class Element(Kernel):
    """
    Kernel given by samples: an element of a uniform space, centered on node
    ``n // 2`` along each axis.
 
    Its spectrum is ``cell_volume * DFT`` of the samples, the discrete
    approximation of the continuous Fourier transform. All samples are used
    as given; the kernel's reach, and so the padding, is its half-width. It
    can be used with any `Convolution` space of the same grid spacing.
 
    Parameters
    ----------
    element : DiscretizedSpaceElement
        Kernel samples.
    """
 
    def __init__(self, element):
        space = element.space
        _check_space(element.space)
        self.cell_sides = np.asarray(space.cell_sides, dtype=float)
        self.values = _to_numpy(element.asarray())
 
    def _check_spacing(self, cell_sides):
        if not np.allclose(cell_sides, self.cell_sides, rtol=1e-12):
            raise ValueError(f'kernel spacing {self.cell_sides} differs from '
                             f'grid spacing {np.asarray(cell_sides)}')
 
    def _spectrum(self, space):
        self._check_spacing(space.cell_sides)
        # embed with center at index 0, wrapping (and summing)
        # if larger than the grid
        kpad = np.zeros(space.shape)
        pos = np.ix_(*[np.mod(np.arange(K) - K // 2, L)
                       for K, L in zip(self.values.shape, space.shape)])
        np.add.at(kpad, pos, self.values)
        return space.cell_volume * scipy.fft.rfftn(kpad)
 
    def radius(self, space):
        self._check_spacing(space.cell_sides)
        return np.array([(K // 2) * h for K, h in
                         zip(self.values.shape, self.cell_sides)])
 
    def __repr__(self):
        return f'Element(shape={self.values.shape})'


class Separable(Kernel):
    """
    Kernel whose spectrum is a product of 1D factors, one per axis.
 
    Each axis has one parameter (a single value or one per axis). Subclasses
    implement ``_factor(w, p)``, the 1D spectrum at angular frequencies ``w``
    for parameter ``p``, and ``_radius(space)``. The Nyquist bin of each
    factor is made consistent with a real kernel (its real part is kept).
 
    Parameters
    ----------
    param : float or Sequence
        Per-axis parameter, a single value or one per axis.
    name : str
        Name of the parameter, used in ``repr``.
    dtype : data type (default=float)
        Data type of the parameter.
    """
 
    def __init__(self, param, name, dtype=float):
        self._param = np.atleast_1d(np.asarray(param, dtype=dtype))
        self._name = name
 
    def _params(self, d):
        return np.broadcast_to(self._param, (d,))
 
    def _factor(self, w, p):
        """1D spectrum at angular frequencies ``w`` for parameter ``p``."""
        raise NotImplementedError
 
    def _spectrum(self, space):
        d = space.ndim
        factors = []
        for axis, (L, h, p) in enumerate(zip(space.shape, space.cell_sides,
                                             self._params(d))):
            last = axis == d - 1
            H = np.asarray(self._factor(_frequencies(L, h, last), p), dtype=complex)
            factors.append(_nyquist_real(H, L, last))
        return reduce(np.multiply.outer, factors)
 
    def __repr__(self):
        return f'{type(self).__name__}({self._name}={self._param.tolist()})'
  
 
class Shift(Separable):
    """
    Shift by ``T``: ``k(x) = delta(x - T)``, so ``(k * f)(x) = f(x - T)``.
 
    Spectrum ``exp(-i w T)``, with ``k_hat(0) = 1``. Shifts by whole cells
    are exact; other shifts are band-limited (sinc) interpolation, which
    rings near sharp features. The Nyquist bin keeps ``cos(w_N T)``.
 
    Parameters
    ----------
    T : float or Sequence of float
        Shift in physical units, a single value or one per axis.
    """
 
    def __init__(self, t):
        super().__init__(t, 't')
 
    def _factor(self, w, t):
        return np.exp(-1j * w * t)
 
    def _radius(self, space):
        return np.abs(self._params(space.ndim))
 
 
class Derivative(Separable):
    """
    Partial derivative ``d^order``: spectrum ``prod_k (i w_k)**order_k``.
 
    On its own this is the spectral derivative, whose spatial reach is not
    bounded; its radius is 0, so it is meant as a factor, e.g.
    ``Gaussian(std) * Derivative((2, 0))`` is the second z-derivative of the
    Gaussian, padded by the Gaussian's reach. Nyquist bins of odd orders are
    set to 0, the average of ``+w_N`` and ``-w_N``.
 
    Parameters
    ----------
    order : int or Sequence of int
        Derivative order, a single value or one per axis.
    """
 
    def __init__(self, order):
        order = np.atleast_1d(np.asarray(order))
        if not np.issubdtype(order.dtype, np.integer) or np.any(order < 0):
            raise ValueError(f'order must be non-negative integers, got {order}')
        super().__init__(order, 'order', dtype=int)
 
    def _factor(self, w, o):
        return (1j * w) ** int(o)
 
    def _radius(self, space):
        return np.zeros(space.ndim)
  
 
class Rectangle(Separable):
    """
    Normalized box of width ``s``: ``k(x) = 1 / s`` for ``|x| < s / 2``,
    else 0, per axis.
 
    Spectrum ``sin(w s / 2) / (w s / 2)`` (``sinc``), with ``k_hat(0) = 1``.
    The kernel has compact support of half-width ``s / 2``, but its sharp
    edges are represented only up to the Nyquist frequency, so the sampled
    result rings (Gibbs) and the ringing is not confined to the support.
 
    Parameters
    ----------
    s : float or Sequence of float
        Width in physical units, a single value or one per axis.
    """
 
    def __init__(self, s):
        super().__init__(s, 's')
        if np.any(self._param <= 0):
            raise ValueError(f's must be positive, got {self._param}')
 
    def _factor(self, w, s):
        return np.sinc(w * s / (2 * np.pi))
 
    def _radius(self, space):
        return 0.5 * self._params(space.ndim)
 
 
class Gaussian(Separable):
    """
    Normalized Gaussian density with standard deviation ``s`` per axis.
 
    ``k(x) = prod_k exp(-x_k**2 / (2 s_k**2)) / (sqrt(2 pi) s_k)``, with
    ``k_hat(w) = prod_k exp(-s_k**2 w_k**2 / 2)``.
 
    Parameters
    ----------
    std : float or Sequence of float
        Standard deviation in physical units, a single value or one per axis.
    truncate : float (default=8.0)
        Reach in units of ``std`` (padding width of non-periodic axes).
    """
 
    def __init__(self, s, truncate=8.0):
        super().__init__(s, 's')
        if np.any(self._param <= 0):
            raise ValueError(f's must be positive, got {self._param}')
        self.truncate = float(truncate)
 
    def _factor(self, w, s):
        return np.exp(-0.5 * (s * w) ** 2)
 
    def _radius(self, space):
        return self.truncate * self._params(space.ndim)

 
def _check_space(space):
    """Return ``space`` if it is a uniformly discretized space, else raise.
 
    Needed because a non-uniform space has no single spacing: ODL then
    reports ``cell_sides`` as NaN instead of failing.
    """
    if not (isinstance(space, odl.DiscretizedSpace) and space.is_uniform):
        raise TypeError(f'expected a uniform DiscretizedSpace '
                        f'(e.g. from odl.uniform_discr), got {space!r}')
    return space
 
 
def _frequencies(L, h, last):
    """Angular frequencies of one axis of the rfftn grid."""
    return 2 * np.pi * (scipy.fft.rfftfreq(L, h) if last
                        else scipy.fft.fftfreq(L, h))
 
 
def _nyquist_real(H, L, last):
    """Make the Nyquist bin of a 1D factor consistent with a real kernel:
    it stands for both +w_N and -w_N, so use the average, Re(H)."""
    if L % 2 == 0:
        i = -1 if last else L // 2
        H[i] = H[i].real
    return H
 
 
def _to_numpy(a):
    try:
        return np.asarray(a)
    except (TypeError, RuntimeError):
        return np.asarray(a.cpu())                 # e.g. a CUDA tensor
 
 
