using JSON
using GZip
using LinearAlgebra
using Plots
gr()
default(left_margin=12Plots.mm, right_margin=6Plots.mm,
        top_margin=4Plots.mm, bottom_margin=8Plots.mm,
        titlefontsize=11, guidefontsize=10, tickfontsize=9, legendfontsize=9)

function main()

    # ==================================================
    # 1. CONFIGURATION & LOADING
    # ==================================================

    file_path = "measurement_004.json.gz"

    f_carrier = 2.4e9
    fs        = 20e6
    c         = 3e8

    λ = c / f_carrier
    d = 0.14 * λ   # antenna spacing
    wrap180(x) = mod(x + 180.0, 360.0) - 180.0

    println("Loading file: $file_path...")
    data_raw = GZip.open(file_path) do io
        JSON.parse(io)   # parse JSON file into Julia dictionary
    end

    angles_deg = Float64.(data_raw["pos_degree"])   # extract angle from pos_degree
    num_positions = length(angles_deg)              # one AoA per position

    sample_range = 200:2600
    num_samples = length(sample_range)

    num_antennas = 4
    antenna_channels = ["adca", "adcb", "adcc", "adcd"]

    # ==================================================
    # 2. BUILD STEERING MATRIX
    # ==================================================

    num_angles = length(angles_deg)
    A = zeros(ComplexF64, num_antennas, num_angles)   # antennas × angles

    for angle_idx in 1:num_angles
        θ = deg2rad(angles_deg[angle_idx])
        for ant_idx in 0:num_antennas-1
            phase = 2π * ant_idx * d * sin(θ) / λ
            A[ant_idx+1, angle_idx] = exp(im * phase)
        end
    end

    # Normalize dictionary once
    A_normalized = zeros(ComplexF64, size(A))
    for col in 1:size(A, 2)
        A_normalized[:, col] = A[:, col] / norm(A[:, col])
    end
    display(A_normalized)

    # ==================================================
    # 3. STORAGE ARRAYS
    # ==================================================

    true_angles      = zeros(Float64, num_positions)
    estimated_angles = zeros(Float64, num_positions)
    correlations_arr = zeros(Float64, num_positions)
    residuals_arr    = zeros(Float64, num_positions)

    println("\nRunning OMP over all positions...\n")

    # ==================================================
    # 4. LOOP OVER ALL POSITIONS
    # ==================================================
    Y = zeros(ComplexF64, num_antennas, num_samples)   # measurement matrix

    for target_index in 1:num_positions

        snapshot = data_raw["data"][target_index]

        for ant in 1:num_antennas
            channel = antenna_channels[ant]
            real_part = Float64.(snapshot[channel * "_real"][sample_range])
            imag_part = Float64.(snapshot[channel * "_imag"][sample_range])
            Y[ant, :] = real_part + im * imag_part
        end

        # ---- OMP (1-sparse) ----
        correlations = [
            norm(A_normalized[:, i]' * Y)
            for i in 1:size(A_normalized, 2)
        ]

        # --- correlation peak check plot ---
        if target_index == 110
            p_spec = plot(angles_deg, correlations,
                          title="Correlation Spectrum (Position $target_index)",
                          xlabel="Angle (deg)", ylabel="Magnitude",
                          legend=false)
            display(p_spec)
        end

        best_idx = argmax(correlations)

        A_sub = A_normalized[:, best_idx:best_idx]
        x_est = A_sub \ Y
        residual = Y - A_sub * x_est

        true_angles[target_index]      = angles_deg[target_index]
        estimated_angles[target_index] = angles_deg[best_idx]
        correlations_arr[target_index] = correlations[best_idx]
        residuals_arr[target_index]    = norm(residual)

        println("Processed $target_index / $num_positions")
    end

    # ==================================================
    # 4b. MEGA GIF (Visualization of OMP Behavior)
    # ==================================================

    mega_gif_path = joinpath(homedir(), "Desktop", "omp_y_all_pos_degree.gif")
    println("Generating Mega GIF for OMP...")

    anim = @animate for pos in 1:num_positions

        # ---- Recompute Y for this position ----
        snapshot = data_raw["data"][pos]
        Y_tmp = zeros(ComplexF64, num_antennas, num_samples)

        for ant in 1:num_antennas
            channel = antenna_channels[ant]
            Y_tmp[ant, :] = Float64.(snapshot[channel * "_real"][sample_range]) .+
                            im .* Float64.(snapshot[channel * "_imag"][sample_range])
        end

        # ---- Compute correlation spectrum ----
        correlations_tmp = [norm(A_normalized[:, i]' * Y_tmp) for i in 1:num_angles]
        peak_idx = argmax(correlations_tmp)
        norm_corr = correlations_tmp ./ maximum(correlations_tmp)

        # ---- Subplot 1: Correlation Spectrum ----
        p1 = plot(
            angles_deg, norm_corr,
            title = "OMP Correlation Spectrum (Position $pos)",
            xlabel = "Angle (deg)",
            ylabel = "Normalized Correlation",
            ylim = (0, 1),
            lw = 2,
            color=:dodgerblue,
            fillrange = 0,
            fillalpha = 0.15,
            label = "Correlation",
            framestyle=:box, legend=:topleft,xticks=-180:30:180
        )

        scatter!(
            p1,
            [angles_deg[peak_idx]],
            [norm_corr[peak_idx]],
            color = :red,
            marker = :dtriangle,
            markersize = 7,
            label = "OMP Peak"
        )
        vline!(
            p1,
            [angles_deg[peak_idx]],
            color = :red,
            lw = 2.5,
            linestyle = :dash,
            label = "Estimate"
        )
        # vertical line at the true angle for this position
        vline!(
            p1,
            [angles_deg[pos]],
            color = :green,
            lw = 2,
            linestyle = :dash,
            label = "True Angle"
        )
        scatter!(
            p1,
            [angles_deg[pos]],
            [norm_corr[pos]],
            color = :green,
            marker = :star5,
            markersize = 8,
            label = "True Peak"
        )
        mirror_a = wrap180(180.0 - angles_deg[pos])
        vline!(
            p1,
            [mirror_a],
            color = :gray,
            lw = 1,
            linestyle = :dot,
            label = "mirror $(round(Int, mirror_a))°"
        )

        annotate!(
            p1,
            [(angles_deg[pos] + 2,
              norm_corr[pos] + 0.05,
              text("True: $(round(angles_deg[pos], digits=1))°", 10, :green))]
        )

        annotate!(
            p1,
            [(angles_deg[peak_idx] + 2,
              norm_corr[peak_idx],
              text("Est: $(round(angles_deg[peak_idx], digits=1))°", 10, :red))]
        )

        # ---- Subplot 2: True vs Estimated Angle Tracking ----
        idx_range = 1:pos
        p2 = plot(
            idx_range,
            abs.(estimated_angles[1:pos]),
            xlabel = "Measurement Index",
            ylabel = "Angle (deg)",
            title  = "OMP Angle Tracking (Position $pos)",
            xlim   = (0, num_positions),
            ylim   = (0, 185),
            color=:dodgerblue,
            marker     = :circle,
            markersize = 4,
            markerstrokewidth = 0,
            lw         = 2,
            label  = "Estimated",
            xticks = 0:30:num_positions,
            yticks = 0:30:180,
            framestyle=:box, legend=:topleft
        )

        plot!(
            p2,
            idx_range,
            abs.(true_angles[1:pos]),
            color = :red,
            lw = 2,
            label = "True Angle"
        )

        # ---- Combine into a 2×1 layout ----
        plot(p1, p2, layout = (2, 1), size = (900, 700))

    end

    gif(anim, mega_gif_path, fps = 1.5)
    println("Mega GIF saved to Desktop: $mega_gif_path")

    # ==================================================
    # 5. PRINT TABLE
    # ==================================================

    println("\nIndex | True Angle | Estimated | Correlation | Residual")
    println("-----------------------------------------------------------")

    for i in 1:num_positions
        println(rpad(i,6), " | ",
                rpad(round(true_angles[i], digits=2),12), " | ",
                rpad(round(estimated_angles[i], digits=2),10), " | ",
                rpad(round(correlations_arr[i], digits=4),12), " | ",
                round(residuals_arr[i], digits=4))
    end

    # ==================================================
    # 6. PLOT TRUE vs ESTIMATED & INDEX vs ANGLES
    # ==================================================
    out_dir = @__DIR__

    # ---- Plot 1: True vs Estimated ----
    p1 = plot(
        true_angles,
        abs.(estimated_angles),
        seriestype = :scatter,
        xlabel = "True Angle (deg)",
        ylabel = "Estimated Angle (deg)",
        title  = "OMP: True vs Estimated",
        label  = "Estimated (Abs)",
        markerstrokewidth = 0,
        color=:dodgerblue,
        markersize = 4,
        alpha = 1,
        xticks = -180:30:180,
        yticks = -180:30:180,
        size = (900, 420),
        framestyle=:box
    )
    plot!(p1, true_angles, abs.(true_angles), label="True Angle", color=:red)
    savefig(p1, joinpath(out_dir, "omp_true_vs_est.png"))
    display(p1)

    # ---- Plot 2: Angle Tracking by Index ----
    indices = 1:num_positions
    p3 = plot(
        indices,
        abs.(true_angles),
        label = "True Angle",
        color = :red,
        linestyle = :solid,
        xlabel = "Measurement Index",
        ylabel = "Angle (deg)",
        title = "Angle Tracking by Index",
        xticks = 0:30:num_positions,
        yticks = 0:30:180,
        size = (900, 420),
        framestyle=:box
    )
    plot!(p3, indices, abs.(estimated_angles),
        seriestype = :scatter,
        label = "Estimated (Abs)",
        markerstrokewidth = 0,
        markersize = 4,
        alpha =1,
        color=:dodgerblue
    )
    savefig(p3, joinpath(out_dir, "omp_index_track.png"))
    display(p3)

    # ==================================================
    # 7. PLOT SIGNAL AMPLITUDE
    # ==================================================

    Ts = 1/fs
    t_us = (0:num_samples-1) .* Ts .* 1e6

    p2 = plot(
        t_us,
        real.(Y[1, :]),
        label  = "Ant 1",
        xlabel = "Time [µs]",
        ylabel = "Amplitude",
        title  = "Received Signals (Last Pos)",
        lw     = 1,
        size = (900, 420),
        framestyle=:box
    )
    for ant in 2:num_antennas
        plot!(p2, t_us, real.(Y[ant, :]), label = "Ant $ant")
    end
    savefig(p2, joinpath(out_dir, "omp_rx_signal.png"))
    display(p2)

    # ---- Combined vertical stack ----
    final_plot = plot(p1, p3, p2, layout = (3, 1), size=(1000, 1000))
    display(final_plot)

end

main()