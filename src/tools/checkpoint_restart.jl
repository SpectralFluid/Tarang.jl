# Publication can briefly move an MPI directory aside while replacing it.
function _checkpoint_exists(stem)
    previous = joinpath(stem * ".tarang-publish", "previous")
    return isfile(stem * ".nc") || isdir(stem) || isdir(previous) || isfile(previous * ".nc")
end

"""Find the highest iteration published under this checkpoint series stem."""
function _latest_checkpoint_iteration(path::AbstractString)
    stem = abspath(_checkpoint_series_stem(path))
    dir = dirname(stem)
    prefix = basename(stem) * "_iteration"
    isdir(dir) || throw(ArgumentError("restart!: checkpoint directory '$dir' does not exist."))

    latest = -1
    for name in readdir(dir; sort=false)
        startswith(name, prefix) || continue
        entry = joinpath(dir, name)
        suffix = chopprefix(name, prefix)
        if endswith(suffix, ".nc") && isfile(entry)
            suffix = chopsuffix(suffix, ".nc")
        elseif endswith(suffix, ".tarang-publish") && isdir(entry)
            # An overwrite can move a previously published generation here.
            # The slab reader can still open it through the public stem.
            previous = joinpath(entry, "previous")
            (isdir(previous) || isfile(previous * ".nc")) || continue
            suffix = chopsuffix(suffix, ".tarang-publish")
        elseif !isdir(entry)
            continue
        end
        iteration = tryparse(Int, suffix)
        if iteration !== nothing && iteration > latest && string(iteration) == suffix
            latest = iteration
        end
    end

    latest >= 0 || throw(ArgumentError("restart!: no checkpoint generations found for '$path'."))
    return latest
end

"""
    restart!(solver, path_or_writer; iteration=:latest) -> solver

Restore the checkpoint at a fixed path. If only numbered checkpoints exist,
restore the highest saved iteration. Pass a `Checkpointer` with
`overwrite=false` to select exclusively from its numbered checkpoints.
For an explicit iteration, prefer its numbered checkpoint if present. A fixed
checkpoint can also satisfy the request if its stored iteration matches.

All ranks restore the same generation. A missing or corrupt selected checkpoint
raises an error before the solver advances or installs its fields. To recover
from an older generation, specify its iteration explicitly. For a manually named
checkpoint written by `save_state`, call `load_state!(solver, filename)`.
"""
function restart!(solver::InitialValueSolver, path::AbstractString; iteration=:latest)
    return restart!(solver, Checkpointer(path); iteration)
end

function restart!(solver::InitialValueSolver, writer::Checkpointer; iteration=:latest)
    isempty(solver.state) && error("restart!: solver.state is empty; nothing to restore.")
    dist = first(solver.state).dist
    path = _shared_slab_path(dist, writer.path)
    selected = _collectively(dist, "restart! checkpoint selection") do
        dist.rank == 0 || return nothing
        stem = _checkpoint_series_stem(path)
        if iteration === :latest
            if writer.overwrite && _checkpoint_exists(stem)
                return (path=stem * ".nc", iteration=nothing)
            end
            number = _latest_checkpoint_iteration(path)
        elseif iteration isa Integer && !(iteration isa Bool) && 0 <= iteration <= typemax(Int)
            number = Int(iteration)
        else
            throw(ArgumentError("restart!: iteration must be :latest or a nonnegative integer."))
        end
        numbered = _checkpoint_generation_path(path, number)
        if writer.overwrite && iteration !== :latest && !_checkpoint_exists(numbered) && _checkpoint_exists(stem)
            return (path=stem * ".nc", iteration=number)
        end
        return (path=numbered, iteration=number)
    end
    dist.size > 1 && (selected = MPI.bcast(selected, 0, dist.comm))
    return _load_checkpoint_state!(solver, selected.path, selected.iteration)
end
