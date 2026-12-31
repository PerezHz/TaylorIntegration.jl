using Documenter
using TaylorIntegration

makedocs(
    modules = [TaylorIntegration],
    format = Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true"),
    clean = false,
    sitename = "TaylorIntegration.jl",
    authors = "Jorge A. Pérez-Hernández and Luis Benet",
    pages = [
        "Home" => "index.md",
        "Background" => ["taylor_method.md", "lyapunov_spectrum.md", "jet_transport.md"],
        "Examples" => [
            "simple_example.md",
            "kepler.md",
            "lorenz_lyapunov.md",
            "pendulum.md",
            "root_finding.md",
            "common.md",
        ],
        "Optimizing: `@taylorize`" => "taylorize.md",
        "API" => [
            "TaylorIntegration" => "api.md",
            "TaylorizeIR" => "taylorize_ir_api.md",
        ],
    ],
)

deploydocs(
    repo = "github.com/PerezHz/TaylorIntegration.jl.git",
    target = "build",
    deps = nothing,
    make = nothing,
    push_preview = true,
)
