# This file is part of the TaylorIntegration.jl package; MIT licensed

const b1 = 3.0

@taylorize xdot1(x, p, t) = b1 - x^2

@taylorize function f1!(dq, q, params, t)
    local N = Int(length(q) / 2)
    local _eltype_q_ = eltype(q)
    local μ = params
    X = Array{_eltype_q_}(undef, N, N)
    accX = Array{_eltype_q_}(undef, N) #acceleration
    for j = 1:N
        accX[j] = zero(q[1])
        dq[j] = q[N+j]
    end
    #compute accelerations
    for j = 1:N
        for i = 1:N
            if i == j
            else
                X[i, j] = q[i] - q[j]
                temp_001 = accX[j] + (μ[i] * X[i, j])
                accX[j] = temp_001
            end #if i != j
        end #for, i
    end #for, j
    for i = 1:N
        dq[N+i] = accX[i]
    end
    nothing
end
