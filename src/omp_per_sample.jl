using JSON
using GZip
using LinearAlgebra
using Statistics
using Plots
using Serialization
gr()
default(left_margin=12Plots.mm, right_margin=6Plots.mm,
        top_margin=4Plots.mm, bottom_margin=8Plots.mm,
        titlefontsize=11, guidefontsize=10, tickfontsize=9, legendfontsize=9)


function main()

    file_path = "measurement_004.json.gz"

    f_carrier = 2.4e9
    fs        = 20e6
    c         = 3e8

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

    # Normalize
    for col in 1:size(A,2)
        A[:,col] /= norm(A[:,col])
    end

    # ==================================================
    # STORAGE
    # ==================================================

    true_angles      = zeros(Float64, num_positions)
    estimated_angles = zeros(Float64, num_positions)
    all_spectra      = zeros(Float64, num_angles, num_positions)  # for the GIF

    println("\nRunning PER-SAMPLE OMP...\n")

    # ==================================================
    # MAIN LOOP
    # ==================================================

    for target_index in 1:num_positions

        snapshot = data_raw["data"][target_index]

        # Load antenna data
        antenna_data = Vector{Vector{ComplexF64}}(undef, num_antennas)

        for ant in 1:num_antennas
            channel = antenna_channels[ant]

            real_part = Float64.(snapshot[channel * "_real"][sample_range])
            imag_part = Float64.(snapshot[channel * "_imag"][sample_range])

            antenna_data[ant] = real_part + im * imag_part
        end

        # Store per-sample estimates
        sample_estimates = zeros(Float64, num_samples)

        # ==================================================
        # LOOP OVER SAMPLES
        # ==================================================

        for s in 1:num_samples

            # Build Y_s (4×1)
            Y_s = zeros(ComplexF64, num_antennas)

            for ant in 1:num_antennas
                Y_s[ant] = antenna_data[ant][s]
            end

            # ---- 1-SPARSE OMP ----
            correlations = [
                abs(dot(A[:, i], Y_s))   # a_i^H * y
                for i in 1:num_angles
            ]

            best_idx = argmax(correlations)

            sample_estimates[s] = angles_deg[best_idx]
        end

        # ==================================================
        # AVERAGING STEP
        # ==================================================

        true_angles[target_index] = angles_deg[target_index]
        estimated_angles[target_index] = mean(sample_estimates)

        # --- full-snapshot correlation spectrum for this position (GIF only) ---
        Y_full = Matrix{ComplexF64}(undef, num_antennas, num_samples)
        for ant in 1:num_antennas
            Y_full[ant, :] = antenna_data[ant]
        end
        all_spectra[:, target_index] = [norm(A[:, i]' * Y_full) for i in 1:num_angles]

        println("Processed $target_index / $num_positions")
    end

    # ==================================================
    # SAVE RESULTS  (so plots can be remade WITHOUT re-running the loop)
    # ==================================================
    serialize("omp_persample_results.jls",
              (angles_deg=angles_deg, true_angles=true_angles,
               estimated_angles=estimated_angles, all_spectra=all_spectra))
    println("Saved omp_persample_results.jls")

    # ==================================================
    # STATIC PLOT
    # ==================================================

    p1 = scatter(
        true_angles,
        abs.(estimated_angles),
        xlabel="True Angle (deg)",
        ylabel="Estimated (Avg, deg)",
        title="Per-Sample OMP (Averaged)",
        label="Estimated",
        markerstrokewidth = 0,
        color=:dodgerblue,
        markersize = 4,
        alpha = 1,
        xticks=-180:30:180,
        yticks=-180:30:180,
        #xlims=(-180, 180),
        #ylims=(-180, 180),
        framestyle=:box,
        legend=:topright,
        size=(900, 420),
    )

    plot!(p1, true_angles, abs.(true_angles), label="True Angle", color=:red, lw=2)

    display(p1)
    savefig(p1, "omp_persample_static.png")

    # ==================================================
    # ANIMATED GIF  (OMP theme — matches the omp_y_all mega-GIF style)
    # ==================================================

    println("\nBuilding OMP per-sample GIF...\n")

    wrap180(x) = mod(x + 180.0, 360.0) - 180.0
    #omp_blue = "#1E5BA8"

    # keep the GIF to ~120 frames regardless of position count
    gif_step      = 1
    frame_indices = 1:num_positions

    anim = @animate for k in frame_indices

        # ----- normalized correlation spectrum for position k -----
        spec    = all_spectra[:, k]
        spec_n  = spec ./ maximum(spec)
        pk_idx  = argmax(spec_n)
        pk_ang  = angles_deg[pk_idx]
        est_ang = estimated_angles[k]
        tru_ang = true_angles[k]
        mir_ang = wrap180(180 - tru_ang)
        tru_idx = argmin(abs.(angles_deg .- tru_ang))

        # ----- TOP: correlation spectrum -----
        p_spec = plot(
            angles_deg, spec_n,
            color=:dodgerblue, lw=2,
            fillrange=0, fillalpha=0.15, fillcolor=:dodgerblue,
            label="Correlation",
            title="OMP Correlation Spectrum Per Sample(Position $k)",
            xlabel="Angle (deg)", ylabel="Normalized Correlation",
            xticks=-180:30:180, xlims=(-180, 180), ylims=(0, 1.10),
            framestyle=:box, legend=:topleft,
        )
        scatter!(p_spec, [pk_ang], [spec_n[pk_idx]],
                 markershape=:dtriangle, color=:red, ms=8,
                 markerstrokecolor=:red, label="OMP Peak")
        vline!(p_spec, [est_ang], color=:red,   ls=:dash, lw=2.5, label="Estimate")
        vline!(p_spec, [tru_ang], color=:green, ls=:dash, lw=2.5, label="True Angle")
        scatter!(p_spec, [tru_ang], [spec_n[tru_idx]],
                 markershape=:star5, color=:green, ms=9,
                 markerstrokecolor=:green, label="True Peak")
        vline!(p_spec, [mir_ang], color=:gray, ls=:dot, lw=1.5,
               label="mirror $(round(Int, mir_ang))°")
        annotate!(p_spec, est_ang - 3, 0.90,
                  text("Est: $(round(est_ang, digits=1))°", :red, 8, :right))
        annotate!(p_spec, tru_ang + 4, 1.00,
                  text("True: $(round(tru_ang, digits=2))°", :green, 8, :left))

        # ----- BOTTOM: angle tracking -----
        p_trk = plot(
            1:num_positions, abs.(true_angles),
            color=:red, lw=2, label="True Angle",
            title="Angle Tracking Per Sample(Position $k)",
            xlabel="Measurement Index", ylabel="Angle (deg)",
            xticks=0:30:num_positions, yticks=0:30:180,
            xlims=(0, num_positions), ylims=(0, 180),
            framestyle=:box, legend=:topright,
        )
        scatter!(p_trk, 1:k, abs.(estimated_angles[1:k]),
                 color=:dodgerblue, ms=4, markerstrokecolor=:dodgerblue, label="Estimated")

        plot(p_spec, p_trk, layout=(2, 1), size=(900, 760),
             left_margin=10Plots.mm, right_margin=8Plots.mm,
             top_margin=4Plots.mm, bottom_margin=8Plots.mm,
             titlefontsize=12, guidefontsize=10, tickfontsize=9, legendfontsize=9)
    end

    gif(anim, "omp_persample.gif", fps=3)
    println("Saved omp_persample.gif and omp_persample_static.png")

end

main()