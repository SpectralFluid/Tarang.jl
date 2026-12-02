# The grid pencil owns all x points and a slab in y. Exchange the three
# prognostic variables together so centered differences wrap across ranks.
function shallow_water_halos(field)
    edge() = similar(field, size(field,1), 3)
    return (send_left=edge(), send_right=edge(), recv_left=edge(), recv_right=edge())
end

function shallow_water_halos!(halos, fields, dist)
    for (k, field) in enumerate(fields)
        halos.send_left[:, k] .= view(field, :, 1)
        halos.send_right[:, k] .= view(field, :, size(field,2))
    end
    if dist.size == 1
        copyto!(halos.recv_left, halos.send_right)
        copyto!(halos.recv_right, halos.send_left)
    else
        Tarang.neighbor_exchange!(halos.send_left, halos.send_right,
            halos.recv_left, halos.recv_right, 1, dist)
    end
end

function shallow_water_rhs!(rhs, fields, halos, f, dist, dx, dy, gravity, depth)
    shallow_water_halos!(halos, fields, dist)
    u, v, η = fields
    du, dv, dη = rhs
    nx, ny = size(u)
    for j in 1:ny, i in 1:nx
        left, right = mod1(i-1, nx), mod1(i+1, nx)
        dudx = (u[right,j] - u[left,j]) / (2dx)
        dvdx = (v[right,j] - v[left,j]) / (2dx)
        dηdx = (η[right,j] - η[left,j]) / (2dx)
        dudy, dvdy, dηdy = ntuple(3) do k
            south = j == 1 ? halos.recv_left[i,k] : fields[k][i,j-1]
            north = j == ny ? halos.recv_right[i,k] : fields[k][i,j+1]
            (north - south) / (2dy)
        end
        du[i,j] = -u[i,j]*dudx - v[i,j]*dudy + f[i,j]*v[i,j] - gravity*dηdx
        dv[i,j] = -u[i,j]*dvdx - v[i,j]*dvdy - f[i,j]*u[i,j] - gravity*dηdy
        dη[i,j] = -depth*(dudx + dvdy)
    end
end

# SSPRK3 also evolves wave modes stably with the centered spatial stencil.
function shallow_water_step!(fields, base, rhs, halos, f, dist, dt, dx, dy, gravity, depth)
    foreach(copyto!, base, fields)
    for weight in (1.0, 0.25, 2/3)
        shallow_water_rhs!(rhs, fields, halos, f, dist, dx, dy, gravity, depth)
        for (q, q0, dq) in zip(fields, base, rhs)
            @. q = (1-weight)*q0 + weight*(q + dt*dq)
        end
    end
end

function compute_energies(u, v, η)
    energy = [0.5H * (sum(abs2,u) + sum(abs2,v)), 0.5g * sum(abs2,η)]
    return MPI.Allreduce(energy, MPI.SUM, comm) ./ (Nx * Ny)
end

function shallow_water_enstrophy(fields, halos, dist, dx, dy, total_points)
    shallow_water_halos!(halos, fields, dist)
    u, v, _ = fields
    nx, ny = size(u)
    total = 0.0
    for j in 1:ny, i in 1:nx
        dvdx = (v[mod1(i+1,nx),j] - v[mod1(i-1,nx),j]) / (2dx)
        south = j == 1 ? halos.recv_left[i,1] : u[i,j-1]
        north = j == ny ? halos.recv_right[i,1] : u[i,j+1]
        total += abs2(dvdx - (north - south)/(2dy))
    end
    return MPI.Allreduce(total, MPI.SUM, dist.comm) / total_points
end
