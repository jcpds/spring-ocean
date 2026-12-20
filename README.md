# 3D Wave Simulations

[Portfolio](https://jcpds.github.io/) · [Watch demo on YouTube](https://youtu.be/_oiNWlUQdh8)

Compare wave propagation in a 3D spring lattice under linear, softening and hardening stiffness models. [Explore the simulation code](main.py).

This version retains the 16 presets (including perpendicular, parallel, three-axis and spherical rotor experiments) and the multicore solver. It adds **Linear**, **Softening**, and **Hardening** radio buttons, a clearer 3440×1440-friendly bottom control strip, and quantitative bond-strain / tangent-stiffness / small-signal-speed diagnostics.

## Run in Git Bash

```bash
python -m pip install -r requirements.txt
python main.py
```

The solver automatically prefers the GTX 1080 via OpenCL. The console and status bar show the selected device. If GPU setup fails, the program prints the reason and uses the CPU. The NVIDIA driver must provide OpenCL. No CUDA toolkit is needed.

Use `SPRING_BACKEND=gpu python main.py` in Git Bash to require GPU execution or `SPRING_BACKEND=cpu python main.py` for the Numba solver. In PowerShell set `$env:SPRING_BACKEND="gpu"` before launching. Force, damping and drift run on the GPU in batches between impulses. Plotting, impulses and diagnostic reductions use the CPU. Initial compilation can take a few seconds.

## Modes and mathematics

All modes keep mass constant. Each spring component connects neighboring displacement components and responds to their **relative displacement** `d`, not total kinetic energy or local energy density. Set `L = Soft scale` (small L triggers nonlinearity at smaller strain). `K` is the unstrained stiffness.

- **Linear**: `F(d) = K*d`; `V(d) = K*d²/2`.
- **Softening**: `F(d) = K*d/sqrt(1+(d/L)²)`; `V(d) = K*d²/(sqrt(1+(d/L)²)+1)`. Tangent stiffness `Keff = K/(1+(d/L)²)^(3/2)`.
- **Hardening**: `F(d) = K*d*sqrt(1+(d/L)²)`; `V(d) = K*L²*((1+(d/L)²)^(3/2)-1)/3`. Tangent stiffness `Keff = K*(1+2*(d/L)²)/sqrt(1+(d/L)²)`.

The nonlinear force is derived from a potential in both modes; no energy is artificially added/removed by updating K each frame. Boundary absorption remains enabled and external impulses inject energy. Parameter changes reset the field automatically so that changes to the Hamiltonian don't corrupt comparisons. The numerical integrator still has finite error.

The new diagnostic line reports maximum bond strain anywhere in the 3D lattice, tangent stiffness at that strain, and the *local small-disturbance* wave speed relative to the unstrained medium, calculated as `sqrt(Keff/K)`. This is **not** a direct measurement of the speed of the large nonlinear wave packet; measure arrival times to test actual propagation.

## Recommended test

Select lattice 65 for speed, use identical presets, K, mass, impulse, delay and phase for each mode. Compare `Soft scale = 0.1` or `0.2` against `Soft scale = 10`. Watch the new diagnostic to confirm that nonlinearity activates. Compare core energy retention after the final excitation.

**Stability caution:** Strong hardening can raise the local natural frequency dramatically. If energy grows spuriously, the time step `DT=0.018` may be too large. Increase Soft scale, lower impulse/K, or reduce `DT` in the script. A change in the color pattern alone does not prove speed change or confinement.

This is an experimental mechanical lattice, not a physical model proving vacuum refractive index depends on electromagnetic energy.
