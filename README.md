# odl_conv
 
Spatial filtering on [ODL](https://github.com/odlgroup/odl) spaces with
kernels defined by their Fourier transforms.
 
A kernel is described by its continuous Fourier transform (its spectrum).
Kernels can be combined with ordinary arithmetic, and `Convolution` turns a
kernel into an ODL operator with boundary handling and an exact adjoint.
 
```python
import odl
import odl_conv
import odl_conv.kernels as K

space = odl.uniform_discr([0, 0], [100, 100], (256, 256))
f = odl.phantom.shepp_logan(space, modified=True)

kernel = K.Rectangle(10)
smooth = odl_conv.Convolution(space, kernel)
f_smooth = smooth(f)
```

## Installation

Install `odl_conv` using `pip`:

```
pip install -e .
```

## Layout
 
| File | Contents |
|---|---|
| `kernels.py` | `Kernel` and its subclasses: spectra and reach |
| `convolution.py` | `Convolution` (the operator), its adjoint, padding |
 
## Kernels
 
Every kernel $k$ is real and centered at $x = 0$. It is defined by its
spectrum
 
$$\hat k(\omega) = \int k(x)\, e^{-i \omega \cdot x}\, dx ,$$
 
and the smoothing kernels have $\hat k(0) = 1$. Parameters are given as a
single value or one value per axis, in physical units.
 
| Kernel | Spatial form (per axis) | Spectrum (per axis) |
|---|---|---|
| `Gaussian(s, truncate=8.0)` | $\dfrac{1}{\sqrt{2\pi}\, s}\, e^{-x^2 / (2 s^2)}$ | $e^{-s^2 \omega^2 / 2}$ |
| `Rectangle(s)` | $\dfrac{1}{s}$ for $\lvert x \rvert < s/2$, else $0$ | $\dfrac{\sin(\omega s / 2)}{\omega s / 2}$ |
| `Shift(t)` | $\delta(x - t)$ | $e^{-i \omega t}$ |
| `Derivative(order)` | $\partial^{n}$ (with $n$ = `order`) | $(i \omega)^{n}$ |
| `Identity()` | $\delta(x)$ | $1$ |
| `Element(element)` | samples of an ODL element, centered on node `n // 2` | $\Delta V \cdot \mathrm{DFT}$ of the samples ($\Delta V$ = cell volume) |
 
Multi-axis kernels are products over the axes (`Separable`).
 
### Kernel algebra
 
All operations act pointwise on the spectra:
 
| Expression | Spectrum | Meaning |
|---|---|---|
| `K1 + K2`, `K1 - K2` | $\hat k_1 \pm \hat k_2$ | sum of kernels |
| `c * K`, `K / c` ($c$ real) | $c\, \hat k$, $\hat k / c$ | scaled kernel |
| `K + c` | $\hat k + c$ | adds $c \cdot$ `Identity()` |
| `K1 * K2` | $\hat k_1 \hat k_2$ | kernels convolved with each other, $k_1 * k_2$ |
| `K ** n` | $\hat k^{\,n}$ | $n$-fold product; `K ** -n` is `1 / K ** n` |
| `K1 / K2`, `c / K` | $\hat k_1 / \hat k_2$ | deconvolution; $\hat k_2$ must be real and strictly positive |
| `abs(K)` | $\lvert \hat k \rvert$ | magnitude of the spectrum |
| `K.conj()` | $\overline{\hat k}$ | reflected kernel $k(-x)$ (cross-correlation) |
 
Examples:
 
```python
G = K.Gaussian(2.0)
 
d_zz = G * K.Derivative((2, 0))                           # second z-derivative of G
log  = G * (K.Derivative((2, 0)) + K.Derivative((0, 2)))  # Laplacian of Gaussian
high = 1 - G                                              # high-pass
tri  = K.Rectangle(4.0) ** 2                              # triangle of width 8
wien = G / (G * G + 1e-3)                                 # regularized inverse of G
 
X, Y = K.Element(x), K.Element(y)
phat = X.conj() * Y / (abs(X.conj() * Y) + 1e-12)         # GCC-PHAT weighting
```
 
### Writing a kernel
 
Use subclass `Kernel` and implement `_spectrum(space)` (the spectrum on the
`rfftn` grid of `space`) and `_radius(space)` (the physical reach per axis).
For a product of 1D factors, use subclass `Separable` and implement
`_factor(w, p)` instead of `_spectrum`.
 
## Convolution
 
```python
odl_conv.Convolution(space, kernel, pad_mode='order0')
```
 
computes
 
$$(k * f)(x) = \int k(x - y)\, f(y)\, dy$$
 
on a uniform ODL space by multiplying with $\hat k$ on a padded grid. The
output is on the same grid as the input.
 
`pad_mode` sets the boundary condition, as a single mode or one per axis:
 
| `pad_mode` | Extension beyond the boundary |
|---|---|
| `'zero'` | zeros |
| `'order0'` | the outmost values repeated |
| `'periodic'` | periodic (no padding needed; exact) |
| `'symmetric'` | mirror, outmost values doubled (as `odl.Gradient`) |
| `'reflect'` | mirror, outmost values not doubled |
 
Non-periodic axes are padded by the kernel's `radius`, so `truncate` sets
the accuracy for kernels with unbounded support. To pad with a constant $p$
instead of zeros, use
 
$$C_p(x) = C_0(x - p) + p \hat k(0),$$
 
where $C_0$ is the convolution with `pad_mode='zero'`.
 
### Properties
 
- **Adjoint:** `C.adjoint` is exact for every `pad_mode` and every kernel
  (correlation, then folding the padding back).
- **Fusion:** sums and real multiples of convolutions on the same space with
  the same `pad_mode` become a single `Convolution` with the combined kernel
  (`smooth + 2 * Convolution(space, d_zz, 'symmetric')` costs one FFT pair).
- **Backends:** index maps and spectra are built once with NumPy; each call
  uses only array-API functions of the space's backend (NumPy; PyTorch
  through ODL's array API, not yet tested).
 
## Limitations
 
- Only uniform discretizations (`odl.uniform_discr`); other spaces raise
  `TypeError`.
- Output has the size of the input. Operations that need a larger output,
  such as full cross-correlation over all shifts, are not covered.
- Kernels with sharp edges (`Rectangle`, fractional `Shift`) ring, because
  they are represented only up to the Nyquist frequency.
- Division amplifies small values of $\hat k_2$; treat deconvolution as an
  inverse problem and regularize.
 
