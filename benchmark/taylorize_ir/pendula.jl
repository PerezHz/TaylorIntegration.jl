# This file is part of the TaylorIntegration.jl package; MIT licensed

# Hand-inlined reference for both macros.
@taylorize function pendula!(dx, x, p, t)
    for i in p[2]
        dx[i] = x[p[1]+i]
        dx[p[1]+i] = -sin(x[i])
    end
    return nothing
end

# The corresponding equations with a loop and two levels of helper calls.
force(q::Taylor1) = -sin(q)

function pendulum!(dx, x, n, i)
    dx[i] = x[n+i]
    dx[n+i] = force(x[i])
    return nothing
end

@taylorize function nested!(dx, x, p, t)
    for i in p[2]
        pendulum!(dx, x, p[1], i)
    end
    return nothing
end
