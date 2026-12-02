# Analyse sensor logs with Julia (standard library only, no package installs).
#
# Input: a numeric CSV with a header row, e.g.
#   moisture,ph,temperature,humidity
#   41.2,6.5,26.0,80.1
#
# Run:  julia julia/soil_analysis.jl data/sensor_log.csv

using Statistics, DelimitedFiles

function rolling_mean(x::Vector{Float64}, w::Int)
    n = length(x)
    out = similar(x)
    for i in 1:n
        lo = max(1, i - w + 1)
        out[i] = mean(@view x[lo:i])
    end
    return out
end

function main(path)
    data, header = readdlm(path, ',', Float64; header=true)
    names = vec(String.(header))

    println("Column summary")
    for (j, name) in enumerate(names)
        col = data[:, j]
        μ, σ = mean(col), std(col)
        # z-score > 3 flags a suspicious reading (sensor fault or real event)
        outliers = σ > 0 ? count(abs.((col .- μ) ./ σ) .> 3) : 0
        smooth = rolling_mean(col, 10)
        println("  $(rpad(name, 12)) mean=$(round(μ, digits=2))  std=$(round(σ, digits=2))  ",
                "outliers=$outliers  last10avg=$(round(smooth[end], digits=2))")
    end
end

if length(ARGS) != 1
    println("usage: julia soil_analysis.jl <sensor_log.csv>")
    exit(1)
end
main(ARGS[1])
