# Configuration

Configure a simulation through its Julia constructors. Set the device, data
type, and MPI mesh on the distributor, the resolution and dealiasing factor
on each basis, and the timestep on the solver. Pass output schedules to the
file handler or checkpoint callback. These arguments determine how the
simulation runs.

Tarang also provides a process-wide configuration dictionary for scripts.
The sections below distinguish values stored in that dictionary from settings
that Tarang applies at startup.

## Startup settings

Set environment variables before loading Tarang.

| Setting | Effect |
|---|---|
| `TARANG_USE_MPI=0` | Skip automatic MPI initialization when importing Tarang. Applications that use MPI can initialize it themselves. |
| `TARANG_FFTW_THREADS` | Set the number of FFTW threads. The default is the Julia thread count for a single rank and one thread per rank for multi-rank runs. |
| `TARANG_LOG_LEVEL` | Select the startup log level. The default is `INFO`. |
| `TARANG_LOG_FILE` | Set the log filename. An empty value selects console logging. |
| `TARANG_CONFIG` | Give a TOML file priority in the configuration search below. |

For example, to run a script with four Julia threads, one FFTW thread, and
debug logging on Unix or macOS:

```bash
TARANG_FFTW_THREADS=1 TARANG_LOG_LEVEL=DEBUG julia --project=. --threads=4 run.jl
```

To change logging during a run, configure the logger directly:

```julia
using Tarang

Tarang.setup_tarang_logging(level="INFO", filename="simulation.log", console=true,
                           mpi_aware=true, format_timestamp=true)
```

## Configuration files

At startup, Tarang starts from built-in defaults, applies environment values
to `Tarang.config`, and then merges the **first existing file** in this order:

1. The path in `TARANG_CONFIG`.
2. `~/.tarang/tarang.toml`.
3. `~/.config/tarang/tarang.toml`.
4. `tarang.toml` in the current working directory.
5. `tarang.toml` in the package root.

A key present in that file takes precedence over the corresponding environment
value in the dictionary. The logger and FFTW thread count read their startup
environment variables directly.

The following `tarang.toml` supplies settings that a simulation script can
read when it constructs its basis:

```toml
[transforms]
DEFAULT_DEALIASING = 1.5
```

```julia
using Tarang

coords = CartesianCoordinates("x")
factor = Tarang.get_dealiasing_factor()
xbasis = RealFourier(coords["x"]; size=64, bounds=(0.0, 2π), dealias=factor)
```

## Runtime configuration

Use `Tarang.print_config()` to see the sections, current values, and loaded
files. You can load another TOML file explicitly, inspect or update a key, and
save selected sections. A script that needs file values to take precedence
should read them before constructing its fields and solvers.

```julia
using Tarang

Tarang.set_value!(Tarang.config, "transforms", "DEFAULT_DEALIASING", 1.5)
@assert Tarang.get_value(Tarang.config, "transforms", "DEFAULT_DEALIASING") == 1.5
Tarang.validate_config(Tarang.config.data)
```

`Tarang.load_config!(path)` returns a Boolean indicating whether the load
succeeded. `Tarang.save_config(path; sections=["transforms"])` writes the
selected section to TOML. Changing the dictionary does not reconfigure an
existing solver or FFT plan.

For execution-specific settings see [Running with MPI](../getting_started/running_with_mpi.md),
[GPU computing](gpu_computing.md), and [Analysis and output](../tutorials/analysis_and_output.md).
