using JSON
using GZip
using LinearAlgebra
using Plots
gr()
default(left_margin=12Plots.mm, right_margin=6Plots.mm,
        top_margin=4Plots.mm, bottom_margin=8Plots.mm,
        titlefontsize=11, guidefontsize=10, tickfontsize=9, legendfontsize=9)

# ==================================================
#  GREEDY SPARSE OLS FUNCTION 
# ==================================================

function greedy_sparse_OLS(Y, A; max_sparsity=1, tol=1e-6)

    M, N = size(A) #m row ant and n column angle, m each antenna, N angles

    residual = copy(Y) #initially copy y=residual

    selected_indices = Int[] #choosen angle 
    A_selected = zeros(ComplexF64, M, 0) #choosen col of A empty matrix with m row and 0 col

    # initialize
    X_est = zeros(ComplexF64, 0, size(Y,2)) #matrix with 0 row & col=size of y ,number of samples

    for k in 1:max_sparsity # for number of sources as we have one source

        best_idx = -1 #no atom selected at start
        best_residual_norm = Inf #initial residual is infinity high no angle found

        for j in 1:N #loop over every possible angle

            if j in selected_indices #if j already selected skip and move to next
                continue
            end

            A_test = hcat(A_selected, A[:, j]) #col concatenate a select and take jth col of A

            X_test  = A_test \ Y #LS (AtH*At)-1*AtH*Y



            R_test = Y - A_test * X_test #it is like y-hat

            res_norm = norm(R_test) #Frobenius norm of the residual.

            if res_norm < best_residual_norm #if new atom give best residual update
                best_residual_norm = res_norm #select best residual norm
                best_idx = j #store best idx
            end
        end

        # Safety check
        if best_idx == -1
            println("Warning: No valid atom found")
            break
        end

        push!(selected_indices, best_idx) #append best idx found to the selected idx list
        A_selected = hcat(A_selected, A[:, best_idx]) #now adding best indx col to selected steering matrix

        # Recompute LS
        X_est = A_selected \ Y #recalulating LS for all new selected atoms or col
        residual = Y - A_selected * X_est #perfect fit residual is zero no need to add more atom

        # Stop early if converged
        if norm(residual) < tol
            break
        end
    end

    return selected_indices, X_est, residual #in the end we have idx,x est,residual

end


# ============================================================
# GIF — OLS selection on MEASUREMENT data:  MIN residual error
#   Same theme as the simulation's ols_residual_selection.gif:
#   darkorange residual curve, "pick the VALLEY", red dashed OLS
#   pick, black dotted true angle, fps = 2.
#
#   For each measurement position we sweep the FIRST OLS atom over
#   every dictionary angle. With unit-norm atoms the single-atom
#   residual has the closed form
#         ‖Y − a_θ x̂‖²  =  ‖Y‖²  −  ‖a_θᴴ Y‖²
#   so the OLS valley = the angle that explains the most energy.
# ============================================================
function build_ols_gif(data_raw, A_normalized, angles_deg, sample_range,
                       antenna_channels, num_antennas;
                       step=1, out="ols_y_all_pos_degree.gif")

    num_positions = length(angles_deg)
    num_samples   = length(sample_range)
    Y = zeros(ComplexF64, num_antennas, num_samples)

    # sort dictionary angles so the residual curve reads left-to-right
    order    = sortperm(angles_deg)
    θ_sorted = angles_deg[order]

    # ---- pass 1: single-atom OLS estimate for EVERY position (drives the tracking panel) ----
    #   argmin residual == argmax explained energy (atoms are unit-norm)
    est = zeros(Float64, num_positions)
    for ti in 1:num_positions
        snap = data_raw["data"][ti]
        for ant in 1:num_antennas
            ch = antenna_channels[ant]
            Y[ant, :] = Float64.(snap[ch * "_real"][sample_range]) .+
                        im .* Float64.(snap[ch * "_imag"][sample_range])
        end
        energy   = vec(sum(abs2, A_normalized' * Y, dims=2))
        est[ti]  = angles_deg[argmax(energy)]
    end

    println("\nBuilding OLS residual-selection GIF...")

    anim = @animate for target_index in 1:step:num_positions

        # build the M×N measurement block for this position
        snapshot = data_raw["data"][target_index]
        for ant in 1:num_antennas
            channel   = antenna_channels[ant]
            real_part = Float64.(snapshot[channel * "_real"][sample_range])
            imag_part = Float64.(snapshot[channel * "_imag"][sample_range])
            Y[ant, :] = real_part + im * imag_part
        end

        # first-atom OLS residual for every candidate angle
        normY2 = sum(abs2, Y)
        energy = vec(sum(abs2, A_normalized' * Y, dims=2))
        err    = sqrt.(max.(0.0, normY2 .- energy))
        err  ./= maximum(err)

        err_sorted = err[order]
        sel_idx    = argmin(err)                 # OLS pick (original ordering)
        sel        = angles_deg[sel_idx]
        truth      = angles_deg[target_index]    # true bearing for this position
        mir        = mod(180.0 - truth + 180.0, 360.0) - 180.0   # ULA sin() front/back twin

        # ---- panel 1: residual valley (which angle OLS picks for THIS position) ----
        p_val = plot(θ_sorted, err_sorted, lw=2, color=:orange,
             fillrange=0, fillalpha=0.20, label="residual",
             xlabel="Dictionary Angle θ [°]",
             ylabel="Normalised Residual  ‖y − a_θ x̂‖",
             title="OLS  →  pick the VALLEY   (position $target_index / $num_positions)",
             xticks=-180:30:180, ylims=(0.0, 1.05), framestyle=:box, legend=:bottomright)
        vline!(p_val, [sel],   lw=2.5, ls=:dash, color=:red,   label="OLS pick = $(round(Int,sel))°")
        vline!(p_val, [truth], lw=1.8, ls=:dot,  color=:black, label="true source $(round(Int,truth))°")
        vline!(p_val, [mir],   lw=1.5, ls=:dot,  color=:gray,  label="mirror $(round(Int,mir))°")
        scatter!(p_val, [sel], [minimum(err_sorted)], ms=8, color=:red, marker=:utriangle, label="")

        # ---- panel 2: True vs Estimated, accumulating up to the current position ----
        upto = 1:target_index
        p_trk = plot(upto, abs.(est[upto]),
             lw=2, color=:orange, marker=:circle, ms=4,markerstrokewidth = 0,
        alpha = 1,
             label="Estimated",
             xlabel="Measurement Index", ylabel="Angle (deg)",
             title="OLS Angle Tracking (Position $target_index)",
             xlims=(0, num_positions), ylims=(0, 185),
             xticks=0:30:num_positions, yticks=0:30:180, framestyle=:box,legend=:bottomright)
        plot!(p_trk, upto, abs.(angles_deg[upto]),
              lw=2, color=:red, label="True Angle")

        plot(p_val, p_trk, layout=(2, 1), size=(950, 900))
    end

    gif(anim, out, fps=10)
    println("Saved: $out")
end


# ==================================================
# MAIN FUNCTION
# ==================================================

function main()

    # ==================================================
    # 1. CONFIGURATION & LOADING
    # ==================================================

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
    # 2. STEERING MATRIX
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
    A_normalized = zeros(ComplexF64, size(A))

    for col in 1:size(A,2)
        A_normalized[:,col] = A[:,col] / norm(A[:,col])
    end

    # ==================================================
    # 3. STORAGE
    # ==================================================

    true_angles      = zeros(Float64, num_positions)
    estimated_angles = zeros(Float64, num_positions)
    residuals_arr    = zeros(Float64, num_positions)

    println("\nRunning Greedy Sparse OLS...\n")

    # ==================================================
    # 4. PROCESS LOOP
    # ==================================================

    Y = zeros(ComplexF64, num_antennas, num_samples)

    for target_index in 1:num_positions

        snapshot = data_raw["data"][target_index]

        # Build measurement matrix
        for ant in 1:num_antennas
            channel = antenna_channels[ant]

            real_part = Float64.(snapshot[channel * "_real"][sample_range])
            imag_part = Float64.(snapshot[channel * "_imag"][sample_range])

            Y[ant,:] = real_part + im * imag_part
        end

        # ==================================================
        # APPLY OLS
        # ==================================================

        selected_indices, X_est, residual = #output
            greedy_sparse_OLS(Y, A_normalized; max_sparsity=1) #input run ols on y, a norm and search for 2 sources

        # Safety fallback if nothing found all empty
        if isempty(selected_indices) 
            println("Warning at index $target_index")
            continue
        end

        # Choose dominant angle, how strong is signal
        energies = [norm(X_est[i,:]) for i in 1:length(selected_indices)] #take norm of xest from selected idx to check how strong is signal
        dominant_idx = selected_indices[argmax(energies)] #out of slected idx select dom idx with high energy

        true_angles[target_index]      = angles_deg[target_index] #store angle from measurement to true angle with idx
        estimated_angles[target_index] = angles_deg[dominant_idx] #store an dom idx to estimate array
        residuals_arr[target_index]    = norm(residual) # residual error store

        println("Processed $target_index / $num_positions")

    end

    # ==================================================
    # 5. PRINT RESULTS
    # ==================================================

    println("\nIndex | True | Estimated | Residual")
    println("--------------------------------------")

    for i in 1:num_positions
        println(
            rpad(i,6)," | ",
            rpad(round(true_angles[i],digits=2),8)," | ",
            rpad(round(estimated_angles[i],digits=2),10)," | ",
            round(residuals_arr[i],digits=4)
        )
    end

    # ==================================================
    # 6. PLOTS
    # ==================================================

    p1 = plot(
        true_angles,
        abs.(estimated_angles),
        seriestype = :scatter,
        xlabel = "True Angle (deg)",
        ylabel = "Estimated Angle (deg)",
        title  = "Greedy Sparse OLS: True vs Estimated",
        label  = "Estimated",
        color = :orange,
        markerstrokewidth = 0,
        alpha = 1,
        xticks = -180:30:180,
        yticks = 0:30:180,
        size = (900, 420),
        markersize = 4,
        framestyle=:box, legend=:bottomright
    )

    plot!(p1, true_angles, abs.(true_angles), label="True Angle", color=:red, lw=2)

    indices = 1:num_positions

    # ---- p2: x-axis is Measurement Index (fixed ticks), true angle in red ----
    p2 = plot(
        indices,
        abs.(true_angles),
        label  = "True Angle",
        color  = :red,
        lw     = 2,
        xlabel = "Measurement Index",
        ylabel = "Angle (deg)",
        title  = "Angle Tracking",
        xticks = 0:30:num_positions,
        yticks = 0:30:180,
        ylims  = (0, 185),
        size   = (900, 420),
        framestyle=:box, legend=:bottomright
    )

    plot!(
        p2,
        indices,
        abs.(estimated_angles),
        seriestype = :scatter,
        label = "Estimated",
        color = :orange,
        markerstrokewidth = 0,
        markersize = 4,
         alpha = 1,
    )

    final_plot = plot(p1, p2, layout=(2,1), size=(900,800))

    display(final_plot)
    display(p1)
    display(p2)

    # ==================================================
    # 7. OLS RESIDUAL-SELECTION GIF (same theme as simulation)
    # ==================================================
    build_ols_gif(data_raw, A_normalized, angles_deg, sample_range,
                  antenna_channels, num_antennas; step=1)
end

main()