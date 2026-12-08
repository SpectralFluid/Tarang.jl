# GPU Transform Dispatch

Every `GPU()` field transforms on its device, regardless of array size.
Unsupported device layouts raise an error.

```julia
using CUDA, Tarang

coords = CartesianCoordinates("x", "y")
dist = Distributor(coords; dtype=Float64, device=GPU())
xb = RealFourier(coords["x"]; size=16, bounds=(0.0, 2π))
yb = RealFourier(coords["y"]; size=16, bounds=(0.0, 2π))
field = ScalarField(Domain(dist, (xb, yb)), "θ")
set_gpu_fft_mode!(field, :gpu)   # require the GPU backend explicitly
set_gpu_fft_mode!(field, :auto)  # default; still always on-device for GPU fields
```

For CPU transforms, construct a `CPU()` distributor and transfer the inputs.
Setting `:cpu` on a GPU field is rejected.
