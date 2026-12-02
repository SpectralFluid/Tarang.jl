#!/usr/bin/env julia

"""
NetCDF Merge Script for Tarang.jl

Command-line utility for merging per-processor NetCDF files created by Tarang.jl
Provides easy workflow integration for post-processing.

USAGE:
    julia merge_netcdf.jl [OPTIONS] HANDLER_NAME [HANDLER_NAME2 ...]

EXAMPLES:
    # Basic merge
    julia merge_netcdf.jl snapshots
    
    # Merge with cleanup 
    julia merge_netcdf.jl --cleanup snapshots analysis
    
    # Merge all available sets for a handler
    julia merge_netcdf.jl snapshots

    # Merge specific set with custom output
    julia merge_netcdf.jl --set=2 --output=my_output.nc snapshots
    
    # Different merge modes
    julia merge_netcdf.jl --mode=concat snapshots
    julia merge_netcdf.jl --mode=reconstruct analysis
    
    # Auto-discover and merge all handlers
    julia merge_netcdf.jl --auto --cleanup
    
    # Quiet mode
    julia merge_netcdf.jl --quiet snapshots

OPTIONS:
    --set=N              Set number to merge (default: all discovered sets)
    --output=FILE        Destination for a single handler and set
    --mode=MODE          Merge mode: concat, reconstruct, decomp (default: reconstruct)
    --cleanup            Delete source files after successful merge
    --auto               Auto-discover all mergeable handlers
    --quiet              Minimal output
    --help, -h           Show this help message
    --version, -v        Show version information

MERGE MODES:
    concat      - Concatenate data with processor dimension
    reconstruct - Reconstruct global fields (averaging method) 
    decomp      - Domain decomposition reconstruction (advanced)

FILE STRUCTURE:
Input files should follow Tarang.jl naming:
    snapshots_s1/snapshots_s1_p0.nc    # Processor 0
    snapshots_s1/snapshots_s1_p1.nc    # Processor 1  
    snapshots_s1/snapshots_s1_p2.nc    # Processor 2
    ...

Output:
    snapshots_s1/snapshots_s1.nc  # Merged file for direct set directories
    snapshots/snapshots_s1.nc     # Merged file for nested handler directories
    
With --cleanup, original processor files are deleted after successful merge.
"""

using Pkg

const PROJECT_ROOT = dirname(@__DIR__)

# Use the package environment even when the script is invoked directly from a
# checkout without `--project`.
Pkg.activate(PROJECT_ROOT; io=devnull)
if !(PROJECT_ROOT in LOAD_PATH)
    push!(LOAD_PATH, PROJECT_ROOT)
end

using Tarang

# Version info from package metadata; avoids depending on private module globals.
const VERSION = string(pkgversion(Tarang))
const SCRIPT_NAME = "merge_netcdf.jl"

# Keep the CLI surface in scripts/ and the NetCDF merge mechanics in
# src/tools/netcdf_merge.jl so scripts stay thin wrappers around library
# functionality. `parse_arguments` lives in merge_netcdf_cli.jl.
include(joinpath(@__DIR__, "merge_netcdf_cli.jl"))

function str_to_merge_mode(mode_str::String)
    mode_lower = lowercase(mode_str)
    # Convert user-facing strings into the internal merge-mode constants used by
    # the library implementation.
    if mode_lower == "concat"
        return SIMPLE_CONCAT
    elseif mode_lower == "reconstruct"
        return RECONSTRUCT
    elseif mode_lower == "decomp" || mode_lower == "domain_decomp"
        return DOMAIN_DECOMP
    else
        error("Unknown merge mode: $mode_str. Use: concat, reconstruct, decomp")
    end
end

function print_banner(verbose::Bool)
    if verbose
        println("=" * "="^58)
        println("  Tarang.jl NetCDF File Merger v$VERSION")
        println("     Merge per-processor NetCDF files")
        println("=" * "="^58)
        println()
    end
end

function normalize_handler_arg(handler::String)
    value = strip(handler)
    isempty(value) && throw(ArgumentError("Handler name cannot be empty"))
    parts = splitpath(normpath(value))
    last(parts) in (".", "..") && throw(ArgumentError("Expected a handler name in '$handler'"))
    path = abspath(joinpath(parts...))
    isempty(basename(path)) && throw(ArgumentError("Expected a handler name in '$handler'"))
    return path
end

# Each discovered working directory directly contains the rank files or the set
# directory. A nested handler keeps its historical <handler>/<handler>_sN.nc
# output location. Prefer a direct set if both layouts exist.
function discover_handler_sets(handler::String, requested_set::Int; fallback::Bool=true)
    name = basename(handler)
    sets = Dict{Int,String}()
    for root in (dirname(handler), handler)
        isdir(root) || continue
        for number in get(find_mergeable_handlers(root), name, Int[])
            requested_set in (0, number) && get!(sets, number, root)
        end
    end
    if isempty(sets) && fallback
        sets[max(1, requested_set)] = dirname(handler)
    end
    return sort!(collect(sets); by=first)
end

function auto_discover_and_merge(args)
    requested_set = args["set"]
    names = Set{String}(keys(find_mergeable_handlers()))
    for entry in readdir(".")
        isdir(entry) || continue
        haskey(find_mergeable_handlers(entry), entry) && push!(names, entry)
    end
    handlers = filter!(name -> !isempty(discover_handler_sets(
        abspath(name), requested_set; fallback=false)), sort!(collect(names)))
    if isempty(handlers)
        println("No mergeable handlers found in current directory")
        return false
    end
    return merge_specific_handlers(merge(args, Dict("handlers" => handlers)))
end

function merge_specific_handlers(args)
    verbose = !args["quiet"]
    handlers = unique(normalize_handler_arg.(args["handlers"]))
    if isempty(handlers)
        println("No handler names provided.")
        return false
    end
    mode = str_to_merge_mode(args["mode"])
    requested_set = args["set"]
    requested_set >= 0 || throw(ArgumentError("--set must be nonnegative"))
    jobs = NetCDFMerger[]
    for handler in handlers
        name = basename(handler)
        for (set_number, workdir) in discover_handler_sets(handler, requested_set)
            output = args["output"]
            if isempty(output) && workdir == handler
                output = joinpath(workdir, "$(name)_s$(set_number).nc")
            end
            push!(jobs, NetCDFMerger(joinpath(workdir, name); set_number, output_name=output,
                                     merge_mode=mode, cleanup=args["cleanup"], verbose))
        end
    end

    # Resolve existing symlinked parent directories too. Detect collisions before
    # the first job is allowed to publish or clean up its inputs.
    destinations = Set{String}()
    for job in jobs
        path = abspath(job.output_file)
        parent = dirname(path)
        destination = isdir(parent) ? joinpath(realpath(parent), basename(path)) : path
        if destination in destinations
            println("Multiple requested merges would write '$destination'. Specify one handler and set with --output.")
            return false
        end
        push!(destinations, destination)
    end

    successes = 0
    for job in jobs
        ok = merge_files!(job)
        successes += ok
        println(ok ? "Success: " : "Failed: ", job.base_name, "_s", job.set_number)
    end
    println("$successes/$(length(jobs)) successful")
    return successes == length(jobs)
end

function show_help()
    println("""
usage: julia $SCRIPT_NAME [OPTIONS] [HANDLER ...]

Merge per-processor NetCDF files from Tarang.jl.

positional arguments:
  HANDLER              Handler names to merge (e.g., snapshots, analysis)

options:
  -s, --set N          Set number to merge (default: all discovered sets)
  -o, --output FILE    Destination for a single handler and set
  -m, --mode MODE      Merge mode: concat, reconstruct, decomp (default: reconstruct)
  -c, --cleanup        Delete source files after successful merge
  -a, --auto           Auto-discover all mergeable handlers
  -q, --quiet          Minimal output
  -h, --help           Show this help message
  -v, --version        Show version information
""")
    show_usage_examples()
end

function show_usage_examples()
    println("""
USAGE EXAMPLES:

Basic Operations:
  julia merge_netcdf.jl snapshots                    # Merge all snapshots_s* sets
  julia merge_netcdf.jl snapshots analysis           # Merge multiple handlers
  julia merge_netcdf.jl --set=2 snapshots            # Merge specific set

Advanced Options:
  julia merge_netcdf.jl --cleanup snapshots          # Delete source files after merge
  julia merge_netcdf.jl --mode=concat analysis       # Use concatenation merge mode
  julia merge_netcdf.jl --set=1 --output=final.nc snapshots  # Custom output filename

Auto-Discovery:
  julia merge_netcdf.jl --auto                       # Find and merge all handlers
  julia merge_netcdf.jl --auto --cleanup             # Auto-merge with cleanup

Quiet Mode:
  julia merge_netcdf.jl --quiet snapshots            # Minimal output for scripts

File Structure Expected:
  snapshots/
  ├── snapshots_s1/
  │   ├── snapshots_s1_p0.nc    # Processor 0 data
  │   └── snapshots_s1_p1.nc    # Processor 1 data
  └── snapshots_s2/
      ├── snapshots_s2_p0.nc
      └── snapshots_s2_p1.nc

After Merge:
  snapshots/
  ├── snapshots_s1.nc
  └── snapshots_s2.nc
""")
end

function main(argv::AbstractVector{<:AbstractString}=ARGS)
    args = try
        parse_arguments(argv)
    catch e
        e isa ArgumentError || rethrow()
        println(stderr, "Error parsing arguments: ", e.msg)
        println(stderr, "Run `julia $SCRIPT_NAME --help` for usage.")
        return 1
    end

    if args["help"]
        show_help()
        return 0
    elseif args["version"]
        println("$SCRIPT_NAME v$VERSION")
        return 0
    end

    verbose = !args["quiet"]
    
    print_banner(verbose)
    
    try
        if args["auto"]
            success = auto_discover_and_merge(args)
        else
            success = merge_specific_handlers(args)
        end
        
        if success
            verbose && println()
            verbose && println("Merge operation completed successfully!")
            return 0
        else
            verbose && println()
            verbose && println("Some merge operations failed.")
            return 1
        end
        
    catch e
        println("Error during merge: $e")
        if verbose
            println("Stack trace:")
            showerror(stdout, e, catch_backtrace())
        end
        return 1
    end
end

# Run main function if script is executed directly
if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
