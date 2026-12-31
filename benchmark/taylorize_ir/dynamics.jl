# This file is part of the TaylorIntegration.jl package; MIT licensed

# Driven pendulum with a smooth approximation to dry friction.
@taylorize function driven!(dq, q, p, t)
    amplitude, frequency, drag = p
    dq[1] = q[2]
    dq[2] = amplitude * sinpi(frequency * t) - sin(q[1]) - drag * tanh(10 * q[2])
    return nothing
end

# Planar circular restricted three-body problem from test/common.jl.
@taylorize function pcr3bp!(dq, q, p, t)
    local μ = p[1]
    local onemμ = 1 - μ
    x1 = q[1] - μ
    x2 = q[1] + onemμ
    y = q[2]
    ysq = abs2(y)
    r1 = (abs2(x1) + ysq)^1.5
    r2 = (abs2(x2) + ysq)^1.5
    dq[1] = q[3] + y
    dq[2] = q[4] - q[1]
    dq[3] = -(onemμ * x1 / r1) - μ * x2 / r2 + q[4]
    dq[4] = -(onemμ * y / r1) - μ * y / r2 - q[3]
    return nothing
end

# Newtonian gravity in three dimensions. The positions of the n bodies
# occupy the first 3n entries of q, followed by their velocities.
function inverse_cube(x, y, z)
    r2 = abs2(x) + abs2(y) + abs2(z)
    return inv(r2 * sqrt(r2))
end

function pair!(dq, q, μ, i, j)
    n = length(μ)
    a, b = 3(i-1), 3(j-1)
    r = (q[b+1] - q[a+1], q[b+2] - q[a+2], q[b+3] - q[a+3])
    r3 = inverse_cube(r...)
    for k in 1:3
        force = r[k] * r3
        dq[3n+a+k] += μ[j] * force
        dq[3n+b+k] -= μ[i] * force
    end
    return nothing
end

@taylorize function nbody!(dq, q, μ, t)
    local n = length(μ)
    for k in 1:3n
        dq[k] = q[3n+k]
        dq[3n+k] = zero(q[k])
    end
    for i in 1:n
        for j in i+1:n
            pair!(dq, q, μ, i, j)
        end
    end
    return nothing
end
