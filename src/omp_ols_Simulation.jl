using LinearAlgebra, Random, Statistics, Plots
Random.seed!(1234)                 # fixed random seed for reproducible runs
gr()
default(left_margin=12Plots.mm, right_margin=6Plots.mm,
        top_margin=4Plots.mm, bottom_margin=8Plots.mm,
        titlefontsize=11, guidefontsize=10, tickfontsize=9,
        legendfontsize=9)

# ============================================================
# PARAMETERS
# ============================================================
M   = 4                              # receiving antennas (fixed)
K   = 1                              # sources
N   = 1000                           # snapshots per position
fc  = 2.4e9     #Carrier frequency:2.4GHZ
c   = 3e8
λ   = c / fc
d   = 0.5*λ                          # array spacing (0.5λ = ideal case)
SNR = 20.0                           # noise dB
fs  = 20e6                           # ADC sampling rate

SWEEP = collect(-180.0:1.0:180.0)    # turntable rotation positions φ
GRID  = collect(-180.0:1.0:180.0)    # estimation grid (room-frame angles)

TRUE_ABS = 90.0                       # source LOCKED at this fixed room bearing

DOT  = 5                             # estimate marker size (static plots)
GDOT = 6                             # estimate marker size (GIF panels, slightly larger)
CUR  = 7                             # current-position marker size (GIFs)

wrap180(x) = mod(x + 180.0, 360.0) - 180.0   # fold any angle into [−180, 180)
# Angle normalization:
# Maps angles such as 190° → -170°, 270° → -90°, 360° → 0°
# so all bearings remain within the standard AoA range [-180°, 180°)

# ============================================================
# PHYSICAL MODEL  (literal lab setup)
# ------------------------------------------------------------
# The receiving array sits on a turntable and physically ROTATES by φ.
# The source is bolted to a fixed point in the room at bearing TRUE_ABS.
#
#   geometry rotates:   arr = rotate_array(array0, φ)
#   dictionary rebuilt: A   = build_dictionary(arr, λ, GRID)   (room-frame grid)
#   data generated from the source's FIXED ROOM bearing TRUE_ABS,
#   measured by the rotated array:  Y = receive(arr, TRUE_ABS, ...)
#
# The grid estimate therefore comes out as the source's room bearing (≈ constant).
# The RELATIVE bearing seen by the rotating array is then derived:
#       θ_rel(φ) = wrap180(estimate_room − φ)
#
# KEY:  feed the FIXED ABSOLUTE angle into the rotated array — NOT the relative
# angle.  Feeding the relative angle into an already-rotated array applies the
# rotation twice and puts the spurious ULA mirror at 3φ (the "three-line trap").
# ============================================================

# ---- array geometry: M antennas on the x-axis, centred ----
create_array(M, d) = hcat(collect(-(M-1)/2 : (M-1)/2) .* d, zeros(M))   # M×2 ULA -1.5d,-0.5d,0.5d,1.5d
#input M,d
#[-1.5d, -0.5d, 0.5d, 1.5d] array centered at origin
#zeros(M) y-cordinates are zero so ULA on x-axis
# ---- rotate the array on the turntable by φ (degrees) ----
function rotate_array(pos, φ_deg) #Rotates antenna positions pos=array0 antenna position matrix
    φ = deg2rad(φ_deg) #degree to radian
    R = [cos(φ) -sin(φ); sin(φ) cos(φ)] #rotation matrix 2*2, pos=4*2
    return Matrix((R * pos')') #matrix multiplication (2*2)*(2*4)transpose =M×2                                         # M×2
end

# ---- steering vector (2-D, unit-norm) ----
function steering(pos, θ_deg, λ)
    θ = deg2rad(θ_deg)
    k = (2π/λ) .* [cos(θ), sin(θ)] # Computes the spatial wave vector $\mathbf{k}$, showing how the wave phase updates per meter across 2D space
    a = ComplexF64[exp(im * dot(pos[m,:], k)) for m in 1:size(pos,1)] #Calculates the phase delay at antenna element $m$ using the dot product between its spatial position and the wave vector.
    return a ./ norm(a) #Unit norm vector prevents scaling issue
end

build_dictionary(pos, λ, grid) = hcat([steering(pos, θ, λ) for θ in grid]...) #Generates a comprehensive matrix of size $M \times 361$ containing steering vectors for every possible angle in our GRID

# ---- received data: source at fixed room angle, measured by rotated array ----
function receive(pos, θ_room, λ, N, fs, snr_db) #θ_room is true abs Simulates actual physical radio frequency data collection.
    a  = steering(pos, θ_room, λ) #steering vector into a (M*1)
    t  = (0:N-1) ./ fs #Generates a timeline vector containing $N$ discrete time sampling intervals based on our sampling frequency.
    s  = exp.(im .* (2π*1e6 .* t .+ 2π*rand())) #Generates a complex baseband sinusoidal signal with a $1\text{ MHz}$ offset frequency and a randomized global initial phase
    Yc = a * transpose(s) #forms the clean, noise-free spatial-temporal data matrix of size $M \times N$ by propagating the signal through the array steering vector.
    σ  = sqrt(mean(abs2, Yc) / (10^(snr_db/10) * 2)) #Calculates the necessary standard deviation for Additive White Gaussian Noise (AWGN) to accurately mimic the requested snr_db
    return Yc .+ σ .* (randn(M,N) .+ im.*randn(M,N)) #Injects complex-valued random zero-mean Gaussian noise into each antenna's data stream across all snapshots.
end

# ============================================================
# OMP  (selects by MAX correlation)
# ============================================================
function omp(Y, A, K)
    R = copy(Y); idx = Int[] #initializes the residual matrix with the original raw signal matrix ,empty integer vector of chosen atoms
    for _ in 1:K #_ is a throwaway loop variable (you don't need the counter, just K iterations
        scores = vec(sum(abs2, A'R, dims=2)) #correlation energy of each atom with the current residual.
        #Project the residual onto the dictionary $A$ via conjugate transposition (A'). It sums the energy across all snapshots to evaluate which dictionary angle matches best.
        for i in idx; scores[i] = -Inf; end #restrict already choosen atoms
        push!(idx, argmax(scores)) #returns the index of the largest score; OMP's defining move is "pick the most-correlated atom.
        As = A[:, idx]; R = Y - As*(As\Y) #least square  and calculate new residual
    end
    return idx
end

# ============================================================
# OLS  (selects by MIN residual error) — equivalent to OMP for K=1
# ============================================================
#Instead of picking the index based on the highest raw projection correlation like OMP, OLS explicitly tests every single unselected candidate vector by forming a trial matrix At = hcat(As, A[:, j]), computing the remaining algebraic residual norm after a full least-squares reconstruction, and selecting the candidate that minimizes this residual error (e < best_e).
function ols(Y, A, K)
    G = size(A, 2); idx = Int[] #number of columns = G = 361 (the dictionary atoms, one per grid angle)
    As = zeros(ComplexF64, size(A,1), 0) #Creates an empty matrix of complex double-precision numbers with $M$ rows and $0$ columns.
   # As: This is our "active subset" matrix. As the algorithm finds winning angles, their corresponding steering vectors are stored here. It starts completely empty.
    for _ in 1:K #It runs $K$ times (once for every source we want to recover). The underscore _ is used because we just need to loop K$ times
        best_j, best_e = -1, Inf #A placeholder variable to store the column index of the best angle found during this iteration. It starts at -1
        #A placeholder variable to keep track of the lowest residual error. It is initialized to infinity ($\infty$) so that the very first valid error calculated will be smaller than it.
        for j in 1:G #An inner loop that sweeps through every single candidate angle index ($j$) in the dictionary, from $1$ to $361$.
            j in idx && continue #Checks if the current angle index $j$ has already been selected in a previous iteration. if yes skip and continue
            At = hcat(As, A[:, j]) #A[:, j]: Extracts the j-th column (the steering vector representing angle j) from the dictionary matrix.
            #Represents the temporary test matrix containing all previously locked paths plus the new candidate path we are currently testing.
            e  = norm(Y - At*(At\Y)) #It computes how well the matrix At can reconstruct our raw data Y
            if e < best_e #If the residual error e for this specific candidate $j$ is lower than any error we've seen so far    
                best_e = e #Update our record holder for the lowest error to this new lower value 
                best_j = j #Update our record holder for the best matching angle index to $j$
             end
        end
        push!(idx, best_j) #Appends the absolute best dictionary index found
         As = hcat(As, A[:, best_j]) #Permanently appends this vector into our active subset matrix As. Now, on the next iteration of the outer loop, this path is locked in
    end
    return idx #Returns the final array containing the grid indices of the estimated source angles.
end

# ============================================================
# MAIN SWEEP LOOP
#   rotate turntable → rebuild dictionary → measure → OMP → OLS
#   → store ROOM estimate and derived RELATIVE estimate → next
# ============================================================
println("Rotating $M-element array through $(length(SWEEP)) turntable positions...\n")

array0         = create_array(M, d) #Calls your create_array function to establish the baseline baseline coordinates of your 4-element ULA lying flat on the X-axis ($[-1.5d, -0.5d, 0.5d, 1.5d]$)
sweep_idx      = Int[]
omp_room       = Float64[]            # raw room-frame estimate (≈ TRUE_ABS / mirror)
ols_room       = Float64[]
omp_rel        = Float64[]            # derived relative bearing
ols_rel        = Float64[]
true_rel_track = Float64[]            # changing true relative bearing
Y_last         = zeros(ComplexF64, M, N)

for (i, φ) in enumerate(SWEEP) #This loop iterates through every single angle defined in the SWEEP array with index and value of sweep
    arr = rotate_array(array0, φ)                     # 1. rotate geometry (turntable) Rotate the base array by the current angle φ
    A   = build_dictionary(arr, λ, GRID)              # 2. Rebuild the dictionary for the rotated array: one unit-norm steering vector per GRID angle, stacked into the M×361 matrix
    Y   = receive(arr, TRUE_ABS, λ, N, fs, SNR)       # 3. Measure the fixed source: synthesize the 4×1000 noisy data the rotated array would pick up from a source at the fixed room angle TRUE_ABS. Note it's TRUE_ABS (the fixed room angle), not a relative angle — the rotation is already baked into arr, so feeding the absolute angle counts the spin exactly once.
    global Y_last = Y #Y_last = Y would create a brand-new local variable that vanishes when the iteration ends 

    io = omp(Y, A, K)                                 # 4. OMP  Run both algorithms on this step's data. Each returns a vector of chosen column indices; for K = 1, each is a one-element vector.
    il = ols(Y, A, K)                                 # 5. io[1] extracts the single chosen index

    er_o = GRID[io[1]];  er_l = GRID[il[1]]           # room-frame estimates GRID[io[1]] converts that index into the actual angle (in degrees)
    θ_rel = wrap180(TRUE_ABS - φ)                     # true relative bearing this step
#Recording step at the end of each turn table position
    push!(sweep_idx, i) #appends position number loop counter from enumerate sweep
    push!(omp_room, er_o) #the angle OMP picked, in the room frame True ABS or mirror               
    push!(ols_room, er_l) #the angle OLS picked, in the room frame True ABS or mirror 
    push!(omp_rel, wrap180(er_o - φ))    #subtracts the current rotation, turning the room-frame answer into "where the source appears from the spun array's viewpoint."
    push!(ols_rel, wrap180(er_l - φ))   # convert OMP estimate to receiver frame: subtract φ, then wrap
    push!(true_rel_track, θ_rel) #record the true relative bearing (ground truth for comparison)
                                 #θ_rel = wrap180(TRUE_ABS - φ) defined earlier
    println("Idx $i | φ = $(round(φ,digits=1))° | room OMP = $(round(er_o,digits=1))° | rel OMP = $(round(wrap180(er_o-φ),digits=1))° | true rel = $(round(θ_rel,digits=1))°")
end

# ============================================================
# INDEX → φ → REL LOOKUP (every 30th entry)
# ============================================================
#println("\n--- Sweep lookup (every 30th entry) ---")
#println("  idx |   φ [°] | trueRel [°] | OMPrel [°] | OLSrel [°]")
#for k in 1:30:length(sweep_idx)
    #println("  $(lpad(sweep_idx[k],3)) | $(lpad(round(SWEEP[k],digits=1),7)) | $(lpad(round(true_rel_track[k],digits=1),11)) | $(lpad(round(omp_rel[k],digits=1),10)) | $(lpad(round(ols_rel[k],digits=1),10))")
#end

# ============================================================
# ERROR ANALYSIS  (in the relative / receiver frame)
#   A ULA cannot tell front from back across its own axis: the only
#   indistinguishable solution to θ_rel is its reflection −θ_rel.
# ============================================================
mirror = wrap180.(-true_rel_track)                   # correct ULA reflection (relative)
#per-step error = distance to the CLOSER of {true angle, its mirror}
nearest(est) = [min(abs(wrap180(est[i] - true_rel_track[i])), ## gap to true (wrapped, abs)
                    abs(wrap180(est[i] - mirror[i]))) for i in 1:length(SWEEP)] ## gap to mirror
eo = nearest(omp_rel) # OMP per-step error vector 
el = nearest(ols_rel) # OLS per-step error vector
rmse(x) = sqrt(mean(x.^2)) # root-mean-square of an error vector → one number
#mask: source nearly along the array axis (≈0° or ≈±180°) where DoA degenerates
endfire = (abs.(true_rel_track) .< 2) .| (abs.(true_rel_track) .> 178)
println("\nRMSE to nearest valid solution:  OMP = $(round(rmse(eo),digits=3))°   OLS = $(round(rmse(el),digits=3))°")
println("RMSE excluding endfire:          OMP = $(round(rmse(eo[.!endfire]),digits=3))°   OLS = $(round(rmse(el[.!endfire]),digits=3))°")

# ============================================================
# STATIC PLOTS                       (blue = OMP, orange = OLS)
# ============================================================

# ---- Plot 1: relative AoA vs turntable rotation (overlaid OMP + OLS) ----
# Reference lines first, then OMP (larger blue) and OLS (smaller orange) on top.
p1 = plot(SWEEP, true_rel_track, lw=2, color=:black, label="True Relative Target",
          xlabel="Turntable Rotation φ [°]", ylabel="Relative AoA [°]",
          title="Relative Estimated AoA vs. Turntable Rotation",
          xticks=-180:30:180, legend=:topright, size=(900,420),framestyle=:box)
plot!(p1, SWEEP, mirror, lw=1.2, ls=:dash, color=:gray, label="ULA Mirror (−θ)")
scatter!(p1, SWEEP, omp_rel, ms=DOT,     color=:dodgerblue, markerstrokewidth=0, label="OMP")
scatter!(p1, SWEEP, ols_rel, ms=DOT-2.5, color=:orange,     markerstrokewidth=0, label="OLS")
savefig(p1, "01_estimated_vs_rotation.png");  display(p1)

# ---- Plot 2: estimation error ----
p2 = plot(SWEEP, eo, lw=1.2, color=:dodgerblue, label="OMP",
          xlabel="Turntable Rotation φ [°]", ylabel="Error to nearest valid [°]",
          title="Estimation Error  (M=$M, N=$N, SNR=$(SNR) dB)",
          xticks=-180:30:180, legend=:topright, size=(900,420),framestyle=:box)
plot!(p2, SWEEP, el, lw=1.2, color=:orange, label="OLS")
savefig(p2, "02_estimation_error.png");  display(p2)

# ---- Plot 3: received signals ----
nshow = 200
t_us  = (0:nshow-1) ./ fs .* 1e6
p3 = plot(t_us, real.(Y_last[1,1:nshow]), lw=1.4, label="Ant 1",
          xlabel="Time [μs]", ylabel="Amplitude",
          title="Received Signals (last position, first $nshow samples)",
          legend=:topright, size=(900,420),framestyle=:box)
for m in 2:M; plot!(p3, t_us, real.(Y_last[m,1:nshow]), lw=1.4, label="Ant $m"); end
savefig(p3, "03_received_signals.png");  display(p3)

# ---- Plot 4: OMP relative estimate (its own figure, BLUE) ----
p4 = plot(SWEEP, true_rel_track, lw=2, color=:black, label="True Relative Target",
          xlabel="Turntable Rotation φ [°]", ylabel="Relative AoA [°]",
          title="OMP Relative Estimate vs. Turntable Rotation",
          xticks=-180:30:180, yticks=-180:30:180, ylims=(-190,190),
          legend=:topright, size=(900,420),framestyle=:box)
plot!(p4, SWEEP, mirror, lw=1.2, ls=:dash, color=:gray, label="ULA Mirror (−θ)")
scatter!(p4, SWEEP, omp_rel, ms=DOT, color=:dodgerblue,
         markerstrokewidth=0.4, markerstrokecolor=:white, label="OMP estimate")
savefig(p4, "04_omp_estimate.png");  display(p4)

# ---- Plot 5: OLS relative estimate (its own figure, ORANGE) ----
p5 = plot(SWEEP, true_rel_track, lw=2, color=:black, label="True Relative Target",
          xlabel="Turntable Rotation φ [°]", ylabel="Relative AoA [°]",
          title="OLS Relative Estimate vs. Turntable Rotation",
          xticks=-180:45:180, yticks=-180:45:180, ylims=(-190,190),
          legend=:topright, size=(900,420),framestyle=:box)
plot!(p5, SWEEP, mirror, lw=1.2, ls=:dash, color=:gray, label="ULA Mirror (−θ)")
scatter!(p5, SWEEP, ols_rel, ms=DOT, color=:orange,
         markerstrokewidth=0.4, markerstrokecolor=:white, label="OLS estimate")
savefig(p5, "05_ols_estimate.png");  display(p5)

println("Saved: 01_estimated_vs_rotation.png, 02_estimation_error.png, 03_received_signals.png, 04_omp_estimate.png, 05_ols_estimate.png")

# ============================================================
# GIF 1 — OMP selection:  MAX correlation  +  relative tracking
#   Top:    room-frame correlation spectrum (source peak ≈ fixed at TRUE_ABS,
#           mirror peak sweeps), pick + references
#   Bottom: derived RELATIVE bearing accumulated per turntable index
# ============================================================
println("\nBuilding OMP correlation-selection GIF...")

omp_phi       = SWEEP
omp_track_idx = Int[]
omp_track_rel = Float64[]

anim_omp = @animate for (f, φ) in enumerate(omp_phi)
    arr = rotate_array(array0, φ)
    A   = build_dictionary(arr, λ, GRID)
    Y   = receive(arr, TRUE_ABS, λ, N, fs, SNR)

    sc  = vec(sum(abs2, A'Y, dims=2));  sc ./= maximum(sc)
    sel_room = GRID[argmax(sc)]                       # room-frame pick
    sel_rel  = wrap180(sel_room - φ)                  # derived relative pick
    θ_rel    = wrap180(TRUE_ABS - φ)                  # true relative
    mir_room = wrap180(2φ - TRUE_ABS)                 # room-frame ULA mirror
    kind = abs(wrap180(sel_rel - θ_rel)) < abs(wrap180(sel_rel - (-θ_rel))) ? "TRUE source" : "MIRROR image"

    push!(omp_track_idx, f)
    push!(omp_track_rel, sel_rel)

    # ---- top: room-frame correlation spectrum ----
    p_top = plot(GRID, sc, lw=2, color=:dodgerblue, fillrange=0, fillalpha=0.15,
         xlabel="Dictionary Angle θ [°]  (room frame)", ylabel="Norm. Corr. |Aᴴy|²",
         title="OMP Peak Selection  (turntable φ = $(round(Int,φ))°)",
         xticks=-180:30:180, ylims=(0,1.18), legend=:bottomright, label="correlation",framestyle=:box)
    vline!(p_top, [sel_room], lw=2.5, ls=:dash, color=:red,   label="OMP pick = $(round(Int,sel_room))° (room)")
    vline!(p_top, [TRUE_ABS], lw=1.8, ls=:dot,  color=:black, label="true source = $(round(Int,TRUE_ABS))° (room)")
    vline!(p_top, [mir_room], lw=1.5, ls=:dot,  color=:gray,  label="room mirror = $(round(Int,mir_room))°")
    scatter!(p_top, [sel_room], [1.0], ms=CUR, color=:red, marker=:dtriangle, label="")
    annotate!(p_top, 0, 1.12, text("idx $f   |   relative = $(round(Int,sel_rel))°   |   $kind", 9, :black, :center))

    # ---- bottom: relative bearing vs turntable index ----
    # true profile line first, coloured estimate dots ON TOP so they stay visible
    p_bot = plot(1:f, true_rel_track[1:f], lw=2, color=:black, label="true relative profile",
         xlabel="Turntable Index", ylabel="Relative Angle [°]",
         title="Relative Tracking (Receiver Frame)",
         xlims=(0, length(omp_phi)+1), xticks=0:30:length(omp_phi),ylims=(-190,190), yticks=-180:30:180, legend=:bottomright,framestyle=:box)
    scatter!(p_bot, omp_track_idx, omp_track_rel, ms=GDOT, color=:dodgerblue,
         markerstrokewidth=0, label="OMP relative estimate")
    scatter!(p_bot, [f], [sel_rel], ms=CUR, color=:red, label="current")
    yoff = sel_rel > 150 ? -22 : 22
    annotate!(p_bot, f, sel_rel + yoff, text("idx $f → $(round(Int,sel_rel))°", 8, :red, :center))

    plot(p_top, p_bot, layout=(2,1), size=(950,760))
end
gif(anim_omp, "omp_correlation_selection.gif", fps=2)
println("Saved: omp_correlation_selection.gif")

# ============================================================
# GIF 2 — OLS selection:  MIN residual error  +  relative tracking
# ============================================================
println("Building OLS residual-selection GIF...")

ols_phi       = SWEEP
ols_track_idx = Int[]
ols_track_rel = Float64[]

anim_ols = @animate for (f, φ) in enumerate(ols_phi)
    arr = rotate_array(array0, φ)
    A   = build_dictionary(arr, λ, GRID)
    Y   = receive(arr, TRUE_ABS, λ, N, fs, SNR)

    normY2 = sum(abs2, Y)
    energy = vec(sum(abs2, A'Y, dims=2))
    err    = sqrt.(max.(0.0, normY2 .- energy));  err ./= maximum(err)
    sel_room = GRID[argmin(err)]
    sel_rel  = wrap180(sel_room - φ)
    θ_rel    = wrap180(TRUE_ABS - φ)
    mir_room = wrap180(2φ - TRUE_ABS)
    kind = abs(wrap180(sel_rel - θ_rel)) < abs(wrap180(sel_rel - (-θ_rel))) ? "TRUE source" : "MIRROR image"

    push!(ols_track_idx, f)
    push!(ols_track_rel, sel_rel)

    # ---- top: room-frame residual spectrum ----
    p_top = plot(GRID, err, lw=2, color=:orange, fillrange=1, fillalpha=0.12,
         xlabel="Dictionary Angle θ [°]  (room frame)", ylabel="Norm. Residual ‖y − a_θ x̂‖",
         title="OLS Valley Selection  (turntable φ = $(round(Int,φ))°)",
         xticks=-180:30:180, ylims=(-0.05,1.05), legend=:bottomright, label="residual",framestyle=:box)
    vline!(p_top, [sel_room], lw=2.5, ls=:dash, color=:red,   label="OLS pick = $(round(Int,sel_room))° (room)")
    vline!(p_top, [TRUE_ABS], lw=1.8, ls=:dot,  color=:black, label="true source = $(round(Int,TRUE_ABS))° (room)")
    vline!(p_top, [mir_room], lw=1.5, ls=:dot,  color=:gray,  label="room mirror = $(round(Int,mir_room))°")
    scatter!(p_top, [sel_room], [0.0], ms=CUR, color=:red, marker=:utriangle, label="")
    annotate!(p_top, 0, 0.95, text("idx $f   |   relative = $(round(Int,sel_rel))°   |   $kind", 9, :black, :center))

    # ---- bottom: relative bearing vs turntable index ----
    # true profile line first, coloured estimate dots ON TOP so they stay visible
    p_bot = plot(1:f, true_rel_track[1:f], lw=2, color=:black, label="true relative profile",
         xlabel="Turntable Index", ylabel="Relative Angle [°]",
         title="Relative Tracking (Receiver Frame)",
         xlims=(0, length(ols_phi)+1),xticks=0:30:length(ols_phi), ylims=(-190,190), yticks=-180:30:180, legend=:topright,framestyle=:box)
    scatter!(p_bot, ols_track_idx, ols_track_rel, ms=GDOT, color=:orange,
         markerstrokewidth=0, label="OLS relative estimate")
    scatter!(p_bot, [f], [sel_rel], ms=CUR, color=:red, label="current")
    yoff = sel_rel > 150 ? -22 : 22
    annotate!(p_bot, f, sel_rel + yoff, text("idx $f → $(round(Int,sel_rel))°", 8, :red, :center))

    plot(p_top, p_bot, layout=(2,1), size=(950,760))
end
gif(anim_ols, "ols_residual_selection.gif", fps=2)
println("Saved: ols_residual_selection.gif")

println("\nAll static plots and tracking animations compiled successfully.")