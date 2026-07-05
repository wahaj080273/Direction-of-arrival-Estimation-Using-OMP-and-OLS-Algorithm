using JSON
using GZip
using LinearAlgebra
using Plots
using Statistics
using Serialization
using Measures
gr()
default(left_margin=12Plots.mm, right_margin=6Plots.mm,
        top_margin=4Plots.mm, bottom_margin=8Plots.mm,
        titlefontsize=11, guidefontsize=10, tickfontsize=9, legendfontsize=9)


# ==================================================
#  GREEDY SPARSE OLS FUNCTION 
# ==================================================

function greedy_sparse_OLS(Y, A; max_sparsity=1, tol=1e-6)

    M, N = size(A)

    residual = copy(Y)

    selected_indices = Int[]
    A_selected = zeros(ComplexF64, M, 0)

    X_est = zeros(ComplexF64, 0, size(Y,2))

    for k in 1:max_sparsity

        best_idx = -1
        best_residual_norm = Inf

        for j in 1:N

            if j in selected_indices
                continue
            end

            A_test = hcat(A_selected, A[:, j])

            X_test = A_test \ Y
            R_test = Y - A_test * X_test

            res_norm = norm(R_test)

            if res_norm < best_residual_norm
                best_residual_norm = res_norm
                best_idx = j
            end
        end

        if best_idx == -1
            break
        end

        push!(selected_indices, best_idx)
        A_selected = hcat(A_selected, A[:, best_idx])

        X_est = A_selected \ Y
        residual = Y - A_selected * X_est

        if norm(residual) < tol
            break
        end
    end

    return selected_indices, X_est, residual
end


# ==================================================
# MAIN FUNCTION
# ==================================================

function main()

    file_path = "measurement_004.json.gz"

    f_carrier = 2.4e9
    c = 3e8

    λ = c / f_carrier
    d = 0.14 * λ

    println("Loading file: $file_path...")

    data_raw = GZip.open(file_path) do io
        JSON.parse(io)
    end

    angles_deg = Float64.(data_raw["pos_degree"])
    num_positions = length(angles_deg)

    sample_range = 200:2600
    num_samples = length(sample_range)

    num_antennas = 4
    antenna_channels = ["adca", "adcb", "adcc", "adcd"]

    # ==================================================
    # STEERING MATRIX
    # ==================================================

    num_angles = length(angles_deg)

    A = zeros(ComplexF64, num_antennas, num_angles)

    for angle_idx in 1:num_angles
        θ = deg2rad(angles_deg[angle_idx])
        for ant_idx in 0:num_antennas-1
            phase = 2π * ant_idx * d * sin(θ) / λ
            A[ant_idx+1, angle_idx] = exp(im * phase)
        end
    end

    # Normalize columns
    for col in 1:size(A,2)
        A[:,col] /= norm(A[:,col])
    end

    # ==================================================
    # STORAGE (PER SAMPLE)
    # ==================================================

    estimated_angles = zeros(Float64, num_positions, num_samples) #2d matrix row &col
    residuals_arr    = zeros(Float64, num_positions, num_samples) #residual array
    all_resid        = zeros(Float64, num_angles, num_positions)  # residual-vs-angle, for the GIF

    println("\nRunning PER-SAMPLE Greedy Sparse OLS...\n")

    # ==================================================
    # PROCESS LOOP
    # ==================================================

    for target_index in 1:num_positions #num_positions = length(pos_degree) 360 time loop

        snapshot = data_raw["data"][target_index] #extract snapshot from this index

        # Preload all antenna data once
        antenna_data = Vector{Vector{ComplexF64}}(undef, num_antennas) #vector has 4 vector adc inside it

        for ant in 1:num_antennas #loop over number of antenna
            channel = antenna_channels[ant] #channel picks from ant1 adca and ant2 adcb

            real_part = Float64.(snapshot[channel * "_real"][sample_range]) #get ant data for all adc real
            imag_part = Float64.(snapshot[channel * "_imag"][sample_range]) ##get ant data for all adc img

            antenna_data[ant] = real_part + im * imag_part #combine into one 
        end

        # ==================================================
        # LOOP OVER EACH SAMPLE
        # ==================================================

        for s in 1:num_samples #2401 times loop s is sample index 200 to 2600

            # Build single snapshot vector (4×1)
            Y_sample = zeros(ComplexF64, num_antennas, 1) #y matrix per sample so 4*1 

            for ant in 1:num_antennas #4 antenna
                Y_sample[ant,1] = antenna_data[ant][s] #4*1 matrix= pick from antenna one sample for all adc
            end

            selected_indices, X_est, residual =
                greedy_sparse_OLS(Y_sample, A; max_sparsity=1) #now applying OLS on Y sample

            if isempty(selected_indices)
                continue
            end

            energies = [norm(X_est[i,:]) for i in 1:length(selected_indices)]
            dominant_idx = selected_indices[argmax(energies)]

            estimated_angles[target_index, s] = angles_deg[dominant_idx]
            residuals_arr[target_index, s]    = norm(residual)
        end

        # --- residual-vs-angle curve for this position (GIF only) ---
        # For a single unit-norm atom: residual^2 = ||Y||_F^2 - ||a^H Y||^2,
        # so OLS (min residual) selects the same atom as OMP (max correlation).
        Y_full = Matrix{ComplexF64}(undef, num_antennas, num_samples)
        for ant in 1:num_antennas
            Y_full[ant, :] = antenna_data[ant]
        end
        normYF2 = norm(Y_full)^2
        for i in 1:num_angles
            corr2 = norm(A[:, i]' * Y_full)^2
            all_resid[i, target_index] = sqrt(max(normYF2 - corr2, 0.0))
        end

        println("Processed position $target_index / $num_positions")

    end

    # ==================================================
    # SAVE RESULTS  (so plots can be remade WITHOUT re-running the loop)
    # ==================================================

    avg_estimated = vec(mean(estimated_angles, dims=2))
    serialize("ols_persample_results.jls",
              (angles_deg=angles_deg, avg_estimated=avg_estimated,
               estimated_angles=estimated_angles, all_resid=all_resid))
    println("Saved ols_persample_results.jls")

    # ==================================================
    # STATIC PLOT (AVERAGED)
    # ==================================================

    p = scatter(
        angles_deg,
        abs.(avg_estimated),
        xlabel="True Angle (deg)",
        ylabel="Estimated Angle (deg)",
        title="OLS Per Sample Averaged",
        label="Estimated",
        markerstrokecolor= :orange,
        color = :orange,
        markerstrokewidth = 0,
        markersize = 4,
        xticks=-180:30:180,
        yticks=0:30:180,
        #xlims=(-180, 180),
        #ylims=(0, 180),
        framestyle=:box,
        legend=:bottomright,
        size=(900, 420),
        #left_margin=10mm,   # Pushes the plot right so the Y-label fits
        #bottom_margin=10mm
    )

    plot!(p, angles_deg, abs.(angles_deg), label="True Angle", color=:red, lw=2)

    display(p)
    savefig(p, "ols_persample_static.png")

    # ==================================================
    # ANIMATED GIF  (OLS theme — "pick the VALLEY", matches reference)
    # ==================================================

    println("\nBuilding OLS per-sample GIF...\n")

    wrap180(x) = mod(x + 180.0, 360.0) - 180.0
    #ols_orange = "#E07B1A"

    # keep the GIF to ~120 frames regardless of position count
    gif_step      = 1
    frame_indices = 1:gif_step:num_positions

    anim = @animate for k in frame_indices

        # ----- normalized residual curve for position k (OLS picks the valley) -----
        resid   = all_resid[:, k]
        resid_n = resid ./ maximum(resid)
        val_idx = argmin(resid_n)            # the valley = OLS pick
        val_ang = angles_deg[val_idx]
        tru_ang = angles_deg[k]
        mir_ang = wrap180(180 - tru_ang)

        # ----- TOP: residual curve (pick the valley) -----
        p_res = plot(
            angles_deg, resid_n,
            color=:orange, lw=2,
            fillrange=0, fillalpha=0.18, fillcolor=:orange,
            label="Residual",
            title="OLS \u2192 pick the VALLEY   (Position $k / $num_positions)",
            xlabel="Dictionary Angle \u03b8 [\u00b0]", ylabel="Normalised Residual",
            xticks=-180:30:180, xlims=(-180, 180), ylims=(0, 1.10),
            framestyle=:box, legend=:bottomright,
        )
        scatter!(p_res, [val_ang], [resid_n[val_idx]],
                 markershape=:utriangle, color=:red, ms=9,
                 markerstrokecolor=:red, label="")
        vline!(p_res, [val_ang], color=:red, ls=:dash, lw=2.5,
               label="OLS pick = $(round(Int, val_ang))\u00b0")
        vline!(p_res, [tru_ang], color=:black, ls=:dot, lw=2,
               label="true source $(round(tru_ang, digits=2))\u00b0")
        vline!(p_res, [mir_ang], color=:gray, ls=:dot, lw=1.5,
               label="mirror $(round(Int, mir_ang))\u00b0")

        # ----- BOTTOM: angle tracking -----
        p_trk = plot(
            1:num_positions, abs.(angles_deg),
            color=:red, lw=2, label="True Angle",
            title="Angle Tracking (Position $k)",
            xlabel="Measurement Index", ylabel="Angle (deg)",
            xticks=0:30:num_positions, yticks=0:30:180,
            xlims=(0, num_positions), ylims=(0, 180),
            framestyle=:box, legend=:bottomright,
        )
        scatter!(p_trk, 1:k, abs.(avg_estimated[1:k]),
                 color=:orange, ms=4, markerstrokecolor=:orange, label="Estimated")

        plot(p_res, p_trk, layout=(2, 1), size=(900, 760),
             left_margin=10Plots.mm, right_margin=8Plots.mm,
             top_margin=4Plots.mm, bottom_margin=8Plots.mm,
             titlefontsize=12, guidefontsize=10, tickfontsize=9, legendfontsize=9)
    end

    gif(anim, "ols_persample.gif", fps=12)
    println("Saved ols_persample.gif and ols_persample_static.png")

end

main()