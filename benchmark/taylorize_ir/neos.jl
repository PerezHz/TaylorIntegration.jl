# This file is part of the TaylorIntegration.jl package; MIT licensed

using TaylorIntegration
const TI = TaylorIntegration
import TaylorIntegration: TaylorizeIR
include("measure.jl")
include("neos_model.jl")

module Previous
if haskey(ENV, "TAYLORIZE_IR_BASELINE")
    include(abspath(ENV["TAYLORIZE_IR_BASELINE"]))
    include("neos_model.jl")
end
end

# Initial conditions of 2023 DW from NEOs.jl, test/propagation.jl.
jd0 = 2460000.5
q0 = [-9.759018085743707E-01, 3.896554445697074E-01, 1.478066121706831E-01,
      -9.071450085084557E-03, -9.353197026254517E-03, -5.610023032269034E-03]
t0 = jd0 - NEOs.JD_J2000
tf = 365.25
params = NEOs.Parameters(order=15, maxsteps=1000, abstol=1e-12, threads=false)
buffer = NEOs.PropagationBuffer(NEOs.newtonian!, q0, jd0, (t0-tf, t0+tf), params)
p = buffer.dparams
variants = if isdefined(Previous, :TaylorizeIR)
    (current=NEOs.newtonian!, previous=Previous.asteroid!, ir=asteroid!)
else
    (current=NEOs.newtonian!, ir=asteroid!)
end

@show pkgversion(NEOs) p.N - 1
for (label, stop) in (("2023 DW forward", tf), ("2023 DW backward", -tf))
    sol = compare(label, variants, q0, p, stop; order=params.order, abstol=params.abstol)
    ref = taylorinteg(NEOs.newtonian!, q0, 0.0, stop, params.order, params.abstol, p;
        parse_eqs=false, dense=false)
    @assert sol.t == ref.t && sol.x == ref.x
end
