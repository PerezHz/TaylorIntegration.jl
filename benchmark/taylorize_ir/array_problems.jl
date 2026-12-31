# This file is part of the TaylorIntegration.jl package; MIT licensed

# Coupled harmonic oscillators from test/taylorize.jl.
@taylorize function oscillators!(dq, q, μ, t)
    local N = length(μ)
    local S = eltype(q)
    X = Array{S}(undef, N, N)
    acc = Array{S}(undef, N)
    for j in 1:N
        acc[j] = zero(q[1])
        dq[j] = q[N+j]
    end
    for j in 1:N
        for i in 1:N
            if i != j
                X[i,j] = q[i] - q[j]
                tmp = acc[j] + μ[i] * X[i,j]
                acc[j] = tmp
            end
        end
    end
    for i in 1:N
        dq[N+i] = acc[i]
    end
    return nothing
end

# Kuramoto oscillators. The sums of the sines and cosines of the phases
# give the coupling to the other oscillators.
function phases!(dq, q, p)
    ω, K = p
    s = sin.(q)
    c = cos.(q)
    a, b = sum(s), sum(c)
    dq .= ω .+ (K / length(q)) .* (a .* c .- b .* s)
    return nothing
end

@taylorize function kuramoto!(dq, q, p, t)
    phases!(dq, q, p)
    return nothing
end
