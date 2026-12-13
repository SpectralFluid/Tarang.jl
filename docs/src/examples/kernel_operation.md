# KernelOperation: Portable CPU/GPU Kernels

`KernelOperation` launches one KernelAbstractions kernel on CPU or GPU.

Import the kernel macros explicitly. Both packages export `CPU`, so importing
both names unqualified makes `CPU()` ambiguous.

```julia
using Tarang
using KernelAbstractions: @kernel, @index, @Const

# Define a simple kernel (here: y .= α * x)
@kernel function scale_kernel!(y, α, @Const(x))
    i = @index(Global)
    @inbounds y[i] = α * x[i]
end

# Wrap the kernel; the do-block computes the default ndrange from the call arguments
scale_op = KernelOperation(scale_kernel!) do y, α, x
    length(y)  # can return a tuple for multi-dimensional arrays
end

# Example data
device = CPU()  # For a GPU, first load the package for your backend.
x = ones(device, Float64, 1024)
y = zeros(device, Float64, 1024)

# Launch via the operation (auto-selects backend, workgroup, etc.)
scale_op(device, y, 2.0, x)   # y == fill(2.0, 1024)
```

For multidimensional indexing, return the matching `ndrange` tuple.

```julia
@kernel function scale2d!(y, α, @Const(x))
    i, j = @index(Global, NTuple)
    @inbounds y[i, j] = α * x[i, j]
end

op2 = KernelOperation(scale2d!) do y, α, x
    size(y)
end

X = ones(device, Float64, 8, 4)
Y = zeros(device, Float64, 8, 4)
op2(device, Y, 2.5, X)        # Y == fill(2.5, 8, 4)
```

- Pass the target architecture as `device`. For example, `GPU(backend=:cuda, device_id=1)` selects the second CUDA device. For [Metal](../pages/gpu_computing.md), use `Float32` arrays and scalars such as `2f0`.
- `workgroup_size(device, ndrange)` selects the workgroup size.
- Override the default range per call. `scale_op(device, y, 3.0, x; ndrange=512)` touches only the first 512 elements.
- Launches wait by default. With `wait=false`, call `wait(handle)` before reading the result or pass `dependencies=handle` to a later launch.

To launch a raw kernel, pass `launch!` the architecture or an array and an explicit `ndrange`.

```julia
launch!(device, scale_kernel!, y, 4.0, x; ndrange=length(y))
launch!(y, scale_kernel!, y, 5.0, x; ndrange=length(y))
```
