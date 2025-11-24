% RK4EULER_AIRFOIL
% Steady 2D Euler solver for a NACA 0012 airfoil on a body-fitted C-grid.
% Loads grid (grid_airfoil), flow parameters (params_airfoil),
% computes metric terms for (xi,eta) transformation, and marches the
% conservative state Q using a 4-stage explicit Runge–Kutta scheme with a
% local CFL-based pseudo-timestep and Jameson artificial viscosity.
% Applies slip wall BC on the airfoil segment and Dirichlet BC on the
% farfield ring, nd an open (zero-gradient) wake boundary in the i-direction.
% Prints diagnostics (metrics, normals, residuals) and can output Cp and
% flowfield plots for debugging.

function rk4euler_airfoil()

% -------------------- Parameters ---------------------------------------
% Load flow/marching parameters from params_airfoil(), extract gamma,
% and print the basic case settings (Mach, AoA, CFL, iteration count).

    par = params_airfoil(); % Calls parameters from params_airfoil()

    fprintf('RK4 Euler Airfoil Solver\n');
    fprintf('Mach_inf = %.3f, alpha = %.2f deg\n', par.M_inf, par.alpha_deg);
    fprintf('CFL      : %.3f, N_iter = %d\n', par.CFL, par.N_iter);

% -------------------- Grid and metrics ---------------------------------
% Build the physical C-grid and wall geometry (x,z,geom), determine grid
% size (Ni,Nk), define uniform computational spacings dxi and deta, and
% compute the metric terms (met) used for transforming fluxes in the
% curvilinear (xi,eta) coordinate system.

    [x, z, geom] = grid_airfoil(); % calls grid_airfoil to create grids
    [Ni, Nk] = size(x);    % Ni = number of points around the airfoil i
                           % Nk = number of points from wall to farfield k
    
    met = compute_metrics(x, z); % description in sub-function

% ---------- Metric + wall-normal snapshot diagnostics ------------------
% This section computes and prints diagnostic information about the grid
% geometry and transformation metrics. It uses the metric coefficients
% from COMPUTE_METRICS to evaluate:
J = met.J;
    gxi = sqrt(met.x_xi.^2  + met.z_xi.^2);   % Magnitude of vector
    geta = sqrt(met.x_eta.^2 + met.z_eta.^2); % Magnitude of vector

    fprintf('Metrics: Jmin = %.3e, Jmax = %.3e\n', min(J(:)), max(J(:)));
    fprintf('\n Metric snapshot diagnostics\n');
    fprintf('J:        min = %.3e, max = %.3e\n', min(J(:)),   max(J(:)));
    fprintf('|g_xi|:   min = %.3e, max = %.3e\n', min(gxi(:)), max(gxi(:)));
    fprintf('|g_eta|:  min = %.3e, max = %.3e\n', min(geta(:)), max(geta(:)));

    if min(abs(J(:))) < 1e-6
        warning('Jacobian magnitude is very small somewhere (|J| < 1e-6). Possible grid folding.');
    end

    % Look at a few i-slices at wall / mid / far
    k_wall = geom.k_wall;
    k_mid = round(Nk/2);
    k_far = Nk;

    % Indices near LE (x ≈ 0), mid-chord (≈0.5), and TE (≈1)
    i_le = find( abs(x(:,1) - 0.0) == min(abs(x(:,1) - 0.0)), 1 );
    i_midc = find( abs(x(:,1) - 0.5) == min(abs(x(:,1) - 0.5)), 1 );
    i_te = find( abs(x(:,1) - 1.0) == min(abs(x(:,1) - 1.0)), 1 );

    idx_list = [i_le, i_midc, i_te];
    names = {'LE','MID','TE'};

    for ii = 1:numel(idx_list)
        i = idx_list(ii);
        fprintf('\n[i = %d] (%s): x_wall = %.4f, z_wall = %.4f\n', ...
            i, names{ii}, x(i,1), z(i,1));
        fprintf('  J(i,wall/mid/far)    = [%.3e, %.3e, %.3e]\n', ...
            J(i,k_wall), J(i,k_mid), J(i,k_far));
        fprintf('  |g_xi|(wall/mid/far) = [%.3e, %.3e, %.3e]\n', ...
            gxi(i,k_wall), gxi(i,k_mid), gxi(i,k_far));
        fprintf('  |g_eta|(wall/mid/far)= [%.3e, %.3e, %.3e]\n', ...
            geta(i,k_wall), geta(i,k_mid), geta(i,k_far));
    end

    % Wall normal snapshot
    nx = geom.nx_wall(:);
    nz = geom.nz_wall(:);
    dnx = diff(nx);
    dnz = diff(nz);
    fprintf('\n--- Wall normal snapshot ---\n');
    fprintf('Max |Δnx| = %.3e, Max |Δnz| = %.3e\n', max(abs(dnx)), max(abs(dnz)));
    fprintf('--- End metric snapshot diagnostics ---\n\n');


% -------------------- Initialize free-stream Q -------------------------
% Set the entire solution field Q to a uniform freestream state using the
% parameters in PAR, then convert Q to primitive variables (rho,u,v,p,a,M)
% and print initial min/max values for debug.

    Q = initialize_flow(par, x);

    % Initial primitive diagnostics
    [rho, u, v, p, ~, M] = primitives_from_Q(Q, par);
    fprintf('Initial field: rho[min,max] = [%.3e, %.3e]\n', min(rho(:)), max(rho(:)));
    fprintf('               p  [min,max] = [%.3e, %.3e]\n', min(p(:)),   max(p(:)));
    fprintf('               M  [min,max] = [%.3f, %.3f]\n', min(M(:)),   max(M(:)));
    fprintf('               u  [min,max] = [%.3e, %.3e]\n', min(u(:)),   max(u(:)));
    fprintf('               v  [min,max] = [%.3f, %.3f]\n', min(v(:)),   max(v(:)));


% -------------------- Time stepping ------------------------------------
    res_hist_abs  = zeros(par.N_iter, 1); % absolute residual (L2 of delta rho)
    res_hist_norm = zeros(par.N_iter, 1); % normalized by initial value
    
    % History of global conserved quantities (for conservation diagnostics)
    mass_hist  = zeros(par.N_iter, 1);
    mx_hist    = zeros(par.N_iter, 1);
    mz_hist    = zeros(par.N_iter, 1);
    ener_hist  = zeros(par.N_iter, 1);


    for iter = 1:par.N_iter

        % Save old solution for ΔQ residual
        Q0 = Q;

        % --- compute dt from eigenvalues in physical space ---
        dt = compute_dt(Q, met, par);

        % -------- Stage 1 --------
        R1 = compute_residual(Q0, met, par);
        Q1 = Q0 + 0.5*dt * R1;          % half-step
        Q1 = apply_bc(Q1, par, geom);

        % -------- Stage 2 --------
        R2 = compute_residual(Q1, met, par);
        Q2 = Q0 + 0.5*dt * R2;          % half-step
        Q2 = apply_bc(Q2, par, geom);

        % -------- Stage 3 --------
        R3 = compute_residual(Q2, met, par);
        Q3 = Q0 + dt * R3;              % full-step predictor
        Q3 = apply_bc(Q3, par, geom);

        % -------- Stage 4 --------
        R4 = compute_residual(Q3, met, par);
        Q  = Q0 + (dt/6.0) * (R1 + 2.0*R2 + 2.0*R3 + R4);
        Q  = apply_bc(Q, par, geom);

        % --- Nonphysical check: NaN/Inf, negative rho or p ----------------
        if any(~isfinite(Q(:)))
            error('Non-finite values (NaN/Inf) detected in Q at iter = %d.', iter);
        end

        [rho, ~, ~, p, ~, M] = primitives_from_Q(Q, par);

        if any(rho(:) <= 0)
            error('Non-positive density detected at iter = %d. Min rho = %.3e', ...
                  iter, min(rho(:)));
        end

        if any(p(:) <= 0)
            error('Non-positive pressure detected at iter = %d. Min p = %.3e', ...
                    iter, min(p(:)));
        end

        % --------- delta Q-based residual (course-notes style) -----------------
        dQ  = Q - Q0;                      % delta Q for this pseudo-time step
        dRho = dQ(:,:,1);                  % use density component

        % L2 norm of Δρ over the grid
        res_abs = sqrt( mean( dRho(:).^2 ) );
        res_hist_abs(iter) = res_abs;

        if iter == 1
            res0 = res_abs;                % store initial residual
        end
        res_hist_norm(iter) = res_abs / res0;

        % ---- Global conservation diagnostics (mass, momentum, energy) ----
        % Use Q and the Jacobian J to form integral-like sums
        rho  = Q(:,:,1);
        rhou = Q(:,:,2);
        rhov = Q(:,:,3);
        E    = Q(:,:,4);

        mass_hist(iter) = sum(sum( rho  .* J ));
        mx_hist(iter)   = sum(sum( rhou .* J ));
        mz_hist(iter)   = sum(sum( rhov .* J ));
        ener_hist(iter) = sum(sum( E    .* J ));


        % --- Debug info every par.print_every iterations -------------------
        if par.debug && mod(iter, par.print_every) == 0
            fprintf(['Iter %5d : dens-res-ΔQ = %.6e (norm = %.3e), dt = %.3e, ' ...
                     'rho[min,max] = [%.3e, %.3e], p[min,max] = [%.3e, %.3e], ' ...
                     'M[min,max] = [%.3f, %.3f]\n'], ...
                     iter, res_abs, res_abs/res0, dt, ...
                     min(rho(:)), max(rho(:)), ...
                     min(p(:)),   max(p(:)), ...
                     min(M(:)),   max(M(:)));
        end

        % Simple convergence check (loose for first run)
        if iter > 500 && res_abs/res0 < 1e-6
            fprintf('Converged at iter = %d with dens-res-ΔQ = %.3e (norm = %.3e)\n', ...
                    iter, res_abs, res_abs/res0);
            res_hist_abs  = res_hist_abs(1:iter);
            res_hist_norm = res_hist_norm(1:iter);
            break;
        end
    end

    % -------------------- Residual plot (ΔQ-based) -----------------
    if par.plot_residuals
        it = (1:length(res_hist_abs)).';

        figure;
        semilogy(it, res_hist_abs, '-o', 'DisplayName', '|Δρ|_L2');
        hold on;
        semilogy(it, res_hist_norm, '--', 'DisplayName', '|Δρ|_L2 / |Δρ_1|_L2');
        grid on;
        xlabel('Iteration');
        ylabel('Residual');
        title('RK4 Euler Airfoil: ΔQ-based density residual');
        legend('Location','best');
        hold off;
    end

    % -------------------- Conservation history plots -----------------

    if par.plot_conservation
        n_done = find(res_hist_abs ~= 0, 1, 'last');
        if isempty(n_done)
            n_done = par.N_iter;
        end
        iters = 1:n_done;
    
        % Optional: relative deviations from initial totals
        mass_rel = (mass_hist(1:n_done) - mass_hist(1)) / mass_hist(1);
        mx_rel   = (mx_hist(1:n_done)   - mx_hist(1))   / mx_hist(1);
        mz_rel   = (mz_hist(1:n_done)   - mz_hist(1))   / max(1e-16, abs(mz_hist(1))); % avoid /0 if mz0≈0
        ener_rel = (ener_hist(1:n_done) - ener_hist(1)) / ener_hist(1);
    
        figure;
        subplot(2,2,1);
        plot(iters, mass_rel, '-o');
        xlabel('Iteration'); ylabel('\Delta M / M_0');
        title('Global Mass Conservation');
        grid on;
    
        subplot(2,2,2);
        plot(iters, mx_rel, '-o');
        xlabel('Iteration'); ylabel('\Delta P_x / P_{x,0}');
        title('Global X-Momentum Conservation');
        grid on;
    
        subplot(2,2,3);
        plot(iters, mz_rel, '-o');
        xlabel('Iteration'); ylabel('\Delta P_z / P_{z,0}');
        title('Global Z-Momentum Conservation');
        grid on;
    
        subplot(2,2,4);
        plot(iters, ener_rel, '-o');
        xlabel('Iteration'); ylabel('\Delta E / E_0');
        title('Global Energy Conservation');
        grid on;
    end

    % -------------------- Debug flow plots ---------------------------------
    if par.plot_debug
        [~, ~, ~, p, ~, M] = primitives_from_Q(Q, par);


        % (1) Mach number and pressure contour for quick sanity check
        figure;
        contourf(x, z, M, 30, 'LineStyle', 'none');
        colorbar;
        axis equal tight;
        xlabel('x');
        ylabel('z');
        title('Mach number contour (debug)');
        drawnow;

        figure;
        contourf(x, z, p, 30, 'LineStyle', 'none');
        colorbar;
        axis equal tight;
        xlabel('x');
        ylabel('z');
        title('Pressure contour (debug)');
        drawnow;

        % (1b) C-grid visualization: i-lines and k-lines
        figure;
        hold on;
        for i = 1:Ni
            plot(x(i,:), z(i,:), '-');   % constant-i lines
        end
        for k = 1:Nk
            plot(x(:,k), z(:,k), '-');   % constant-k lines
        end
        axis equal tight;
        grid on;
        xlabel('x');
        ylabel('z');
        title('C-grid lines (i-lines and k-lines)');
        hold off;
        drawnow;

        % % (1c) Computational-space grid visualization
        
        figure; hold on; grid on; box on;
        
        % Construct computational coordinates
        xi  = linspace(0,1,Ni);
        eta = linspace(0,1,Nk);
        
        [XI, ETA] = meshgrid(eta, xi);   % note orientation
        
        % Plot xi-lines (vertical in computational space)
        for i = 1:Ni
            plot( XI(i,:), ETA(i,:), 'b-' ); 
        end
        
        % Plot eta-lines (horizontal)
        for k = 1:Nk
            plot( XI(:,k), ETA(:,k), 'r-' ); 
        end
        
        xlabel('\xi');
        ylabel('\eta');
        title('Computational Domain Grid (Uniform [0,1]×[0,1])');
        axis equal tight;

        % (2) Visualize where the slip-wall BC is applied on the C-grid
        visualize_wall_bc(x, z, geom);

        % (3) Compute and plot Cl from Cp_upper and Cp_lower 

        % (3) Compute and plot Cl from Cp_upper and Cp_lower 
        % --- Build airfoil Cp arrays (x_af, z_af, Cp_af) ---

        ref   = freestream_ref(par);
        p_inf = ref.p_inf;
        q_inf = ref.q_inf;

        k_wall = geom.k_wall;
        x_wall = x(:,k_wall);
        z_wall = z(:,k_wall);
        p_wall = p(:,k_wall);

        % Use only the true metal portion of the inner ring
        is_airfoil = geom.is_airfoil(:);

        x_af  = x_wall(is_airfoil);
        z_af  = z_wall(is_airfoil);
        Cp_af = (p_wall(is_airfoil) - p_inf) / q_inf;

        % Ensure airfoil Cp data are sorted from LE to TE
        [x_sorted, sort_idx] = sort(x_af);
        Cp_sorted = Cp_af(sort_idx);
        z_sorted  = z_af(sort_idx);

        % Split upper and lower surfaces
        is_upper = z_sorted >= 0;
        is_lower = z_sorted <= 0;

        x_upper = x_sorted(is_upper);
        x_lower = x_sorted(is_lower);
        Cp_upper = Cp_sorted(is_upper);
        Cp_lower = Cp_sorted(is_lower);

        % Flip upper surface to run from TE → LE → TE
        [x_upper, idx_u] = sort(x_upper, 'descend');
        Cp_upper = Cp_upper(idx_u);

        % Lower surface should run TE → LE → TE
        [x_lower, idx_l] = sort(x_lower, 'ascend');
        Cp_lower = Cp_lower(idx_l);

        % Ensure equal-length x-vectors for integration
        x_common = linspace(0,1,200);
        Cp_u = interp1(x_upper, Cp_upper, x_common, 'linear', 'extrap');
        Cp_l = interp1(x_lower, Cp_lower, x_common, 'linear', 'extrap');

        dCp = Cp_l - Cp_u;
        Cl  = trapz(x_common, dCp);  % trapezoidal integration over chord

        % Plot Cl diagnostic
        figure; hold on; grid on; box on;
        plot(x_common, Cp_u, 'b-', 'DisplayName','Cp Upper');
        plot(x_common, Cp_l, 'r-', 'DisplayName','Cp Lower');
        fill_between = fill([x_common fliplr(x_common)], ...
                            [Cp_l fliplr(Cp_u)], ...
                            [0.85 0.85 0.85], 'EdgeColor','none');
        uistack(fill_between, 'bottom');

        set(gca,'YDir','reverse');
        xlabel('x/c');
        ylabel('C_p');
        title(sprintf('Cl Diagnostic Plot: C_L = %.4f', Cl));
        legend('Location','best');
        drawnow;
    end

    % -------------------- Post-run diagnostics + alarms --------------------
    debug_cp_diagnostics(Q, x, z, met, par, geom);

    fprintf('=== Run complete ===\n');
end

%% ======================================================================
%% Subfunctions
%% ======================================================================

function met = compute_metrics(x, z)
% COMPUTE_METRICS 
% Given the physical grid coordinates x(i,k) and z(i,k), computes the
% curvilinear metric coefficients and inverse Jacobian for the mapping
% from computational space (xi,eta) to physical space (x,z).
%
% For each grid point (i,k), this routine:
%   - Approximates partial derivatives dx/dxi, dz/dxi, dx/deta, dz/deta
%     using one-sided differences at boundaries and centered differences
%     in the interior.
%   - Forms the Jacobian determinant jac = x_xi*z_eta - x_eta*z_xi and
%     stores J 1/jac.
%   - Computes the metric terms x_xi, x_eta, z_xi, z_eta that are used to
%     transform the physical fluxes F,G into computational fluxes Fhat,Ghat
%     in the Euler residual evaluation.

    [Ni, Nk] = size(x); % Ni = number of points around the airfoil i
                        % Nk = number of points from wall to farfield k

    x_xi  = zeros(Ni, Nk); % Initialize x_xi array
    z_xi  = zeros(Ni, Nk); % Initialize z_xi array
    x_eta = zeros(Ni, Nk); % Initialize x_eta array
    z_eta = zeros(Ni, Nk); % Initialize z_eta array
    J     = zeros(Ni, Nk); % Initialize Jacobian

    for k = 1:Nk
        for i = 1:Ni
            % xi derivatives (with respect to index i)
            if i == 1
                dx_dxi = x(2,k) - x(1,k);              % Forward diff.
                dz_dxi = z(2,k) - z(1,k);
            elseif i == Ni
                dx_dxi = x(Ni,k) - x(Ni-1,k);          % Backward diff.
                dz_dxi = z(Ni,k) - z(Ni-1,k);
            else
                dx_dxi = 0.5 * (x(i+1,k) - x(i-1,k));  % Central diff.
                dz_dxi = 0.5 * (z(i+1,k) - z(i-1,k));
            end

            % eta derivatives (with respect to index k)
            if k == 1
                dx_deta = x(i,2) - x(i,1);             % Forward diff.
                dz_deta = z(i,2) - z(i,1);
            elseif k == Nk
                dx_deta = x(i,Nk) - x(i,Nk-1);         % Backward diff.
                dz_deta = z(i,Nk) - z(i,Nk-1); 
            else
                dx_deta = 0.5 * (x(i,k+1) - x(i,k-1)); % Central diff.
                dz_deta = 0.5 * (z(i,k+1) - z(i,k-1));
            end

            % Jacobian determinant
            % Measures how stretched, sheared, or skewed the grid cell is
            % Tells the physical area of a computational cell

            jac = dx_dxi * dz_deta - dx_deta * dz_dxi; 
            J(i,k) = 1.0 / jac;

            x_xi(i,k)  =  dz_deta * J(i,k);
            x_eta(i,k) = -dz_dxi  * J(i,k);
            z_xi(i,k)  = -dx_deta * J(i,k);
            z_eta(i,k) =  dx_dxi  * J(i,k);
        end
    end

    met.J     = J;     % inverse Jacobian at each (i,k)
    met.x_xi  = x_xi;  % metric coefficient associated with derivative in xi
    met.x_eta = x_eta; % metric coefficient associated with derivative in eta
    met.z_xi  = z_xi;  % metric coefficient associated with derivative in xi
    met.z_eta = z_eta; % metric coefficient associated with derivative in eta
end


% ----------------------------------------------------------------------

function Q = initialize_flow(par, x)
% INITIALIZE_FLOW
% Sets the entire flow field to a uniform freestream state.
% Uses par (gamma, rho_inf, M_inf, alpha_deg) to compute
% u_inf, v_inf, p_inf, and E_inf.  
% x and z are used only to size Q (Ni x Nk).  
% So every grid point (i,k) has a 4-component vector that defines flow.

    ref = freestream_ref(par);
    rho_inf = ref.rho_inf;
    u_inf   = ref.u_inf;
    v_inf   = ref.v_inf;
    E_inf   = ref.E_inf;
    % fill Q with these


    [Ni, Nk] = size(x);    % Ni = number of points around the airfoil i
                           % Nk = number of points from wall to farfield k
    nvar = 4;
    Q = zeros(Ni, Nk, nvar); % initializes 3D array for 4 conservation

    Q(:,:,1) = rho_inf;         % conserve density
    Q(:,:,2) = rho_inf * u_inf; % conserve momentum in x-direction
    Q(:,:,3) = rho_inf * v_inf; % conserve momentum in z-direction
    Q(:,:,4) = rho_inf * E_inf; % conserve total energy
end

% ----------------------------------------------------------------------

function [rho, u, v, p, a, M] = primitives_from_Q(Q, par)
% PRIMITIVES_FROM_Q
% Compute rho, u, v, p, a, M from conservative state Q.
% Evolved flowfield back out of Q anytime during the run.
% Primitive variables are needed for diagnostics, plotting, etc.

    gamma = par.gamma;                  % Ratio of specific heats (C_p/C_v)

    rho = Q(:,:,1);                     % Fluid density
    u   = Q(:,:,2) ./ rho;              % Velocity in x-dir
    v   = Q(:,:,3) ./ rho;              % Velocity in z-dir

    p = (gamma - 1.0) .* (Q(:,:,4) ...  % Fluid pressure
        - 0.5 .* rho .* (u.^2 + v.^2));
    a = sqrt(gamma .* p ./ rho);        % Speed of sound
    V = sqrt(u.^2 + v.^2);              % Magnitude of the velocity
    M = V ./ a;                         % Mach number
end

% ----------------------------------------------------------------------

function dt = compute_dt(Q, met, par)
% COMPUTE_DT (metric-based pseudo-time CFL using MET)
% Uses contravariant metric components (x_xi, z_xi, x_eta, z_eta)
% to estimate wave speeds in computational space and choose a global dt.

    [Ni, Nk, ~] = size(Q);

    % Convert conservative -> primitive
    [~, u, v, ~, a, ~] = primitives_from_Q(Q, par);

    % Unpack metrics
    x_xi  = met.x_xi;
    z_xi  = met.z_xi;
    x_eta = met.x_eta;
    z_eta = met.z_eta;

    lambda_max = 0.0;

    for k = 2:Nk-1
        for i = 2:Ni-1

            uik = u(i,k);
            vik = v(i,k);
            aik = a(i,k);

            % Metric vectors (already contravariant)
            gx_xi  = x_xi(i,k);
            gz_xi  = z_xi(i,k);
            gx_eta = x_eta(i,k);
            gz_eta = z_eta(i,k);

            % Magnitudes
            mag_xi  = sqrt(gx_xi^2  + gz_xi^2);
            mag_eta = sqrt(gx_eta^2 + gz_eta^2);

            % Velocity projected along ξ and η directions
            vel_xi  = abs(uik * gx_xi  + vik * gz_xi);
            vel_eta = abs(uik * gx_eta + vik * gz_eta);

            % Acoustic contributions
            a_xi  = aik * mag_xi;
            a_eta = aik * mag_eta;

            % Computational-space eigenvalues (no extra J here)
            lambda_xi  = vel_xi  + a_xi;
            lambda_eta = vel_eta + a_eta;

            % Combine (you can also use sqrt(lambda_xi^2 + lambda_eta^2))
            lambda_loc = lambda_xi + lambda_eta;

            if lambda_loc > lambda_max
                lambda_max = lambda_loc;
            end
        end
    end

    if lambda_max <= 0 || ~isfinite(lambda_max)
        error('compute_dt: Invalid lambda_max = %g', lambda_max);
    end

    dt = par.CFL / lambda_max;
end

% ----------------------------------------------------------------------

function R = compute_residual(Q, met, par)
% COMPUTE_RESIDUAL
% Full residual:
%   dQ/dt = -(1/J)(dFhat/dxi + dGhat/deta) + Jameson viscosity.
% Code uses identical finite differences, so dxi and deta = 1

    % Inviscid part of residuals
    Rinv = compute_inviscid_residual(Q, met, par);
    % Viscous (dissipation) part of residuals
    Rvis = jameson_viscosity(Q, par);

    R = Rinv + Rvis;
end

% ----------------------------------------------------------------------

function Rinv = compute_inviscid_residual(Q, met, par)
% Inviscid part of of residuals is dQ/dt = -(1/J)(dFhat/dxi + dGhat/deta).
% Code uses identical finite differences, so dxi and deta = 1

[Ni, Nk, nvar] = size(Q);   % Ni = number of points around the airfoil i
                            % Nk = number of points from wall to farfield k
                            % nvar = 4 for number of variables

[rho, u, v, p, ~, ~] = primitives_from_Q(Q, par);

    % Initialize Physical fluxes 
    F = zeros(Ni, Nk, nvar);
    G = zeros(Ni, Nk, nvar);

    % Define physical flux
    F(:,:,1) = rho .* u;
    F(:,:,2) = rho .* u.^2 + p;
    F(:,:,3) = rho .* u .* v;
    F(:,:,4) = (Q(:,:,4) + p) .* u;

    G(:,:,1) = rho .* v;
    G(:,:,2) = rho .* u .* v;
    G(:,:,3) = rho .* v.^2 + p;
    G(:,:,4) = (Q(:,:,4) + p) .* v;

    % Define local variables for readability
    J     = met.J;
    x_xi  = met.x_xi;
    z_xi  = met.z_xi;
    x_eta = met.x_eta;
    z_eta = met.z_eta;

    % Initialize computational flux
    Fhat = zeros(Ni, Nk, nvar);
    Ghat = zeros(Ni, Nk, nvar);

    % Loop over 4 variables to build computational flux Fhat and Ghat
    for n = 1:nvar                                
        Fv = F(:,:,n);
        Gv = G(:,:,n);
        Fhat(:,:,n) =  Fv .* z_eta - Gv .* x_eta; 
        Ghat(:,:,n) = -Fv .* z_xi  + Gv .* x_xi;
    end

    % Initialize flux derivatives
    dFhat_dxi  = zeros(Ni, Nk, nvar);
    dGhat_deta = zeros(Ni, Nk, nvar);

    % xi derivatives 
    for n = 1:nvar
        for k = 1:Nk

            % interior points central difference
            for i = 2:Ni-1
                dFhat_dxi(i,k,n) = 0.5 * ( Fhat(i+1,k,n) - ...
                    Fhat(i-1,k,n) );
            end

            % one-sided at boundaries
            dFhat_dxi(1,k,n)  = (-3*Fhat(1,k,n)  + 4*Fhat(2,k,n)  ...
                - Fhat(3,k,n))   / 2;
            dFhat_dxi(Ni,k,n) = ( 3*Fhat(Ni,k,n) - 4*Fhat(Ni-1,k,n) ...
                + Fhat(Ni-2,k,n)) / 2;

        end
    end

    % eta derivatives
    for n = 1:nvar
        for i = 1:Ni

            % interior points central differencing
            for k = 2:Nk-1
                dGhat_deta(i,k,n) = 0.5 * ( Ghat(i,k+1,n) - ...
                    Ghat(i,k-1,n) );
            end

            % one-sided at boundaries 
            dGhat_deta(i,1,n)  = Ghat(i,2,n)   - Ghat(i,1,n);      
            dGhat_deta(i,Nk,n) = Ghat(i,Nk,n)  - Ghat(i,Nk-1,n);  
        end
    end

    % Inviscid residual: dQ/dt = -(1/J)(dFhat/dxi + dGhat/deta) 
    Rinv = zeros(Ni, Nk, nvar);
    for n = 1:nvar
        Rinv(:,:,n) = -(1.0 ./ J) .* ( dFhat_dxi(:,:,n) + ...
            dGhat_deta(:,:,n) );
    end
end

% ----------------------------------------------------------------------

function Rv = jameson_viscosity(Q, par)
% JAMESON_VISCOSITY
% 2nd + 4th difference dissipation in xi and eta.

    [Ni, Nk, nvar] = size(Q);

    % Initializes dissipation term aded to each variable
    Rv = zeros(Ni, Nk, nvar);

    % Dissipation coefficients from parameters
    e2x = par.eps2_xi;  
    e4x = par.eps4_xi;
    e2e = par.eps2_eta;
    e4e = par.eps4_eta;

    % xi direction
    for n = 1:nvar
        for k = 1:Nk
            for i = 3:Ni-2

                % Second-Difference
                D2 = Q(i+1,k,n) - 2*Q(i,k,n) + Q(i-1,k,n);  

                % Fourth-Difference
                D4 = Q(i+2,k,n) - 4*Q(i+1,k,n) + 6*Q(i,k,n) ... 
                                - 4*Q(i-1,k,n) + Q(i-2,k,n);

                % Apply weighted sum damping
                Rv(i,k,n) = Rv(i,k,n) + (e2x*D2 - e4x*D4);      
            end
        end
    end

    % eta direction
    for n = 1:nvar
        for i = 1:Ni
            for k = 3:Nk-2

                % Second-Difference
                D2 = Q(i,k+1,n) - 2*Q(i,k,n) + Q(i,k-1,n);

                % Fourth-Difference
                D4 = Q(i,k+2,n) - 4*Q(i,k+1,n) + 6*Q(i,k,n) ...
                                - 4*Q(i,k-1,n) + Q(i,k-2,n);

                % Apply weighted sum damping
                Rv(i,k,n) = Rv(i,k,n) + (e2e*D2 - e4e*D4);
            end
        end
    end
end

% ----------------------------------------------------------------------

function Q = apply_bc(Q, par, geom)
% APPLY_BC
% Enforces all boundary conditions:
%   (1) Dirichlet freestream on outer ring (k = Nk),
%       - Forces solution to stay freestream at outer boundary
%   (2) Slip-wall BC on airfoil surface using interior state projection.

    ref = freestream_ref(par);
    rho_inf = ref.rho_inf;
    u_inf   = ref.u_inf;
    v_inf   = ref.v_inf;
    E_inf   = ref.E_inf;

    [Ni, Nk, ~] = size(Q);

    % Farfield (outer radius) k = Nk Dirichlet freestream
    for i = 1:Ni
        Q(i,Nk,1) = rho_inf;
        Q(i,Nk,2) = rho_inf * u_inf;
        Q(i,Nk,3) = rho_inf * v_inf;
        Q(i,Nk,4) = rho_inf * E_inf;
    end

    % Wake boundary: zero-gradient in i-direction
    for k = 1:Nk
        % left side of wake
        Q(1 ,k,:) = Q(2 ,k,:);
        % right side of wake
        Q(Ni,k,:) = Q(Ni-1,k,:);
    end

    % Slip wall at k = geom.k_wall (airfoil surface)
    wall = geom.k_wall;     % = 1
    
    % Outward sourface normals on the inner ring 
    nx = geom.nx_wall(:); 
    nz = geom.nz_wall(:);
    
    % interior ring next to the wall (fluid side)
    if wall == 1
        k_in = 2;
    else
        error('Invalid geom.k_wall.');
    end

    % Only enforce slip where the grid actually coincides with airfoil metal
    i_wall_list = geom.i_airfoil(:);   % column vector of indices

    for idx = 1:numel(i_wall_list)
        i = i_wall_list(idx);

        % read interior state
        rho_in = Q(i,k_in,1);
        u_in   = Q(i,k_in,2) / rho_in;
        v_in   = Q(i,k_in,3) / rho_in;
        E_in   = Q(i,k_in,4) / rho_in;

        % Calculate normal velocity components and remove leaving
        % only tangential
        vn = u_in*nx(i) + v_in*nz(i); 
        ut = u_in - vn*nx(i);         
        vt = v_in - vn*nz(i);

        % slip wall: zero normal component
        u_w = ut;
        v_w = vt;

        % conservative vars on the wall
        Q(i,wall,1) = rho_in;
        Q(i,wall,2) = rho_in * u_w;
        Q(i,wall,3) = rho_in * v_w;
        Q(i,wall,4) = rho_in * E_in;
    end
end

% ----------------------------------------------------------------------

function debug_cp_diagnostics(Q, x, z, met, par, geom)
% DEBUG_CP_DIAGNOSTICS
% Post-run checks: flow, BCs, metrics, dissipation, ect..

    fprintf('\n=== DEBUG: Cp / flowfield / BC / metric diagnostics ===\n');

    ref    = freestream_ref(par);
    p_inf  = ref.p_inf;
    q_inf  = ref.q_inf;
    rho_inf = ref.rho_inf;
    M_inf   = ref.M_inf;
    u_inf   = ref.u_inf;
    v_inf   = ref.v_inf;

    % --------- Current primitives ----------------------------------------- 
    [rho, u, v, p, ~, M] = primitives_from_Q(Q, par);

    drho = rho - rho_inf;
    dp = p - p_inf;
    du = u - u_inf;
    dv = v - v_inf;
    dM = M - M_inf;

    fprintf('Global max |p - p_inf| = %.3e (q_inf = %.3e)\n', max(abs(dp(:))), q_inf);
    fprintf('Global max |rho - rho_inf| = %.3e\n', max(abs(drho(:))));
    fprintf('Global max |u - u_inf| = %.3e\n', max(abs(du(:))));
    fprintf('Global max |v - v_inf| = %.3e\n', max(abs(dv(:))));
    fprintf('Global max |M - M_inf| = %.3e\n', max(abs(dM(:))));

    Cp_global_max = NaN;
    if q_inf ~= 0
        Cp_global_max = max(abs(dp(:)))/q_inf;
        fprintf('Global max |Cp-like| = max(|p-p_inf|/q_inf) = %.3e\n', Cp_global_max);
    end

    % --------- "Did the solution move?" variation checks ------------------
    fprintf('Global std(p) = %.3e, std(u) = %.3e, std(v) = %.3e, std(M) = %.3e\n', ...
            std(p(:)), std(u(:)), std(v(:)), std(M(:)));

    % --------- Wall (airfoil) diagnostics ---------------------------------
    i_wall = geom.i_airfoil(:);
    k_wall = geom.k_wall;

    x_wall = x(i_wall, k_wall);
    z_wall = z(i_wall, k_wall);
    p_wall = p(i_wall, k_wall);
    u_wall = u(i_wall, k_wall);
    v_wall = v(i_wall, k_wall);

    nx = geom.nx_wall(i_wall);
    nz = geom.nz_wall(i_wall);

    vn_wall = u_wall .* nx + v_wall .* nz;

    fprintf('\n--- Wall (airfoil) BC diagnostics ---\n');
    fprintf('Wall: range x_wall = [%.3f, %.3f], range z_wall = [%.3f, %.3f]\n', ...
            min(x_wall), max(x_wall), min(z_wall), max(z_wall));
    fprintf('Wall: max |vn_wall| / |M_inf| = %.3e\n', max(abs(vn_wall))/M_inf);

    dnx = diff(nx);
    dnz = diff(nz);
    fprintf('Wall: max |Δnx| = %.3e, max |Δnz| = %.3e (normal variation)\n', ...
            max(abs(dnx)), max(abs(dnz)));

    Cp_wall = (p_wall - p_inf) / q_inf;
    Cp_min  = min(Cp_wall);
    Cp_max  = max(Cp_wall);
    Cp_std  = std(Cp_wall);

    fprintf('Wall Cp: min = %.3e, max = %.3e, std = %.3e\n', Cp_min, Cp_max, Cp_std);
    if Cp_std < 1e-3
        fprintf('WARNING: Wall Cp is nearly flat (std < 1e-3). Flow may be almost freestream.\n');
    end

    % --------- Farfield BC diagnostics ------------------------------------
    fprintf('\n--- Farfield BC diagnostics ---\n');

    k_far = size(z,2);
    p_far = p(:,k_far);
    M_far = M(:,k_far);

    fprintf('Outer (k=Nk): max |p-p_inf| = %.3e, max |M-M_inf| = %.3e\n', ...
            max(abs(p_far - p_inf)), max(abs(M_far - M_inf)));

    if k_far > 2
        k_in = k_far - 1;
        p_inring = p(:,k_in);
        M_inring = M(:,k_in);

        fprintf('Inner ring (k=Nk-1): max |p-p_inf| = %.3e, max |M-M_inf| = %.3e\n', ...
                max(abs(p_inring - p_inf)), max(abs(M_inring - M_inf)));
    end

    i_wake1 = 1;
    i_wake2 = size(z,1);
    
    p_wake1 = p(i_wake1,:);
    p_wake2 = p(i_wake2,:);
    M_wake1 = M(i_wake1,:);
    M_wake2 = M(i_wake2,:);
    
    fprintf('Wake side 1 (i=1) : max |p-p_inf| = %.3e, max |M-M_inf| = %.3e\n', ...
            max(abs(p_wake1 - p_inf)), max(abs(M_wake1 - M_inf)));
    fprintf('Wake side 2 (i=Ni): max |p-p_inf| = %.3e, max |M-M_inf| = %.3e\n', ...
            max(abs(p_wake2 - p_inf)), max(abs(M_wake2 - M_inf)));


    % --------- Metric / transformation diagnostics ------------------------
    fprintf('\n--- Metric / transformation diagnostics ---\n');

    gxi_mag  = sqrt(met.x_xi.^2  + met.z_xi.^2);
    geta_mag = sqrt(met.x_eta.^2 + met.z_eta.^2);

    fprintf('g_xi  : min = %.3e, max = %.3e, std = %.3e\n', ...
         min(gxi_mag(:)), max(gxi_mag(:)), std(gxi_mag(:)));

    fprintf('g_eta : min = %.3e, max = %.3e, std = %.3e\n', ...
         min(geta_mag(:)), max(geta_mag(:)), std(geta_mag(:)));

    dot_ge = met.x_xi .* met.x_eta + met.z_xi .* met.z_eta;
    angle_deg  = acos( dot_ge ./ (gxi_mag .* geta_mag) ) * 180/pi;

    fprintf('Angle(g_xi, g_eta): min = %.1f°, max = %.1f°, mean = %.1f°\n', ...
         min(angle_deg(:)), max(angle_deg(:)), mean(angle_deg(:)));

    % use full wall normal arrays here
    nx_full = geom.nx_wall(:);
    nz_full = geom.nz_wall(:);
    normal_alignment = nx_full .* met.x_eta(:,1) + nz_full .* met.z_eta(:,1);
    fprintf('Wall: mean(n · g_eta) = %.3e, min = %.3e, max = %.3e\n', ...
         mean(normal_alignment), min(normal_alignment), max(normal_alignment));
    if mean(normal_alignment) < 1e-3
        fprintf('WARNING: η-direction is not well aligned with wall normal. Mapping may be weak.\n');
    end

    Jmin = min(met.J(:));
    Jmax = max(met.J(:));
    fprintf('Metrics: Jmin = %.3e, Jmax = %.3e\n', Jmin, Jmax);
    if min(abs(met.J(:))) < 1e-6
        fprintf('WARNING: Very small |J| somewhere (possible folding).\n');
    end

    % --------- Dissipation vs inviscid residual diagnostics ---------------
    fprintf('\n--- Jameson dissipation diagnostics ---\n');

    Rinv = compute_inviscid_residual(Q, met, par);
    Rvis = jameson_viscosity(Q, par);

    Rinv_L2 = sqrt(mean(Rinv(:).^2));
    Rvis_L2 = sqrt(mean(Rvis(:).^2));

    Rinv_max = max(abs(Rinv(:)));
    Rvis_max = max(abs(Rvis(:)));

    fprintf('Inviscid residual:    L2 = %.3e, max = %.3e\n', Rinv_L2, Rinv_max);
    fprintf('Dissipation residual: L2 = %.3e, max = %.3e\n', Rvis_L2, Rvis_max);

    if Rinv_L2 > 0
        ratio_L2 = Rvis_L2 / Rinv_L2;
    else
        ratio_L2 = NaN;
    end
    if Rinv_max > 0
        ratio_max = Rvis_max / Rinv_max;
    else
        ratio_max = NaN;
    end

    fprintf('Dissipation / inviscid ratio: L2 = %.3e, max = %.3e\n', ...
            ratio_L2, ratio_max);

    if ~isnan(ratio_L2)
        if ratio_L2 > 1.0
            fprintf(['WARNING: Jameson dissipation is stronger than inviscid ' ...
                     'residual (ratio_L2 > 1). Consider reducing eps2/eps4.\n']);
        elseif ratio_L2 < 1.0e-2
            fprintf(['WARNING: Jameson dissipation is very weak (ratio_L2 < 1e-2). ' ...
                     'If you see oscillations, consider increasing eps2/eps4.\n']);
        end
    end

    if ~isnan(Cp_global_max)
        if (Cp_std < 1e-3) && (Cp_global_max < 1e-2) ...
                && (std(p(:)) < 1e-3) && (std(M(:)) < 1e-3)
            fprintf(['WARNING: Solution is essentially freestream; ' ...
                     'check wall BC, metrics, and farfield BCs.\n']);
        end
    end

    fprintf('=== End DEBUG diagnostics ===\n\n');
end

% ----------------------------------------------------------------------

function ref = freestream_ref(par)
    gamma   = par.gamma;
    rho_inf = par.rho_inf;
    M_inf   = par.M_inf;
    alpha   = par.alpha_deg * pi/180;

    a_inf = 1.0;                  
    V_inf = M_inf * a_inf;
    u_inf = V_inf * cos(alpha);
    v_inf = V_inf * sin(alpha);
    p_inf = rho_inf / gamma;
    E_inf = p_inf / (rho_inf*(gamma - 1.0)) + 0.5*(u_inf^2 + v_inf^2);
    q_inf = 0.5 * rho_inf * V_inf^2;

    ref.gamma   = gamma;
    ref.rho_inf = rho_inf;
    ref.M_inf   = M_inf;
    ref.alpha   = alpha;
    ref.a_inf   = a_inf;
    ref.V_inf   = V_inf;
    ref.u_inf   = u_inf;
    ref.v_inf   = v_inf;
    ref.p_inf   = p_inf;
    ref.E_inf   = E_inf;
    ref.q_inf   = q_inf;
end

% ----------------------------------------------------------------------

function visualize_wall_bc(x, z, geom)
% VISUALIZE_WALL_BC (corrected)
% Shows:
%   - full k=1 wall ring (gray)
%   - actual metal airfoil portion (red)
%   - LE/TE markers based on geom.i_airfoil

    [Ni, Nk] = size(x);
    k_wall = geom.k_wall;

    x_wall = x(:, k_wall);
    z_wall = z(:, k_wall);

    % TRUE airfoil indices
    i_af = geom.i_airfoil(:);

    % LE/TE from those indices
    [~, idx_le] = min(x_wall(i_af));        % smallest x among metal
    [~, idx_te] = max(x_wall(i_af));        % largest x among metal
    i_le = i_af(idx_le);
    i_te = i_af(idx_te);

    figure; hold on; grid on; box on;

    % Draw the whole C-grid (light gray)
    for k = 1:Nk
        plot(x(:,k), z(:,k), '-', 'Color', 0.85*[1 1 1]);
    end
    for i = 1:Ni
        plot(x(i,:), z(i,:), '-', 'Color', 0.9*[1 1 1]);
    end

    % Full wall ring (k=1) in gray
    plot(x_wall, z_wall, '-', 'Color', 0.7*[1 1 1], 'LineWidth', 1.5);

    % Actual airfoil metal region (BC applied) in red
    plot(x_wall(i_af), z_wall(i_af), 'r.-', 'LineWidth', 2, 'MarkerSize', 12);

    % Mark true LE and TE
    plot(x_wall(i_le), z_wall(i_le), 'ko', 'MarkerSize', 8, 'MarkerFaceColor','k');
    plot(x_wall(i_te), z_wall(i_te), 'ks', 'MarkerSize', 8, 'MarkerFaceColor','k');

    legend({'C-grid', ...
            'Full wall ring (k=1)', ...
            'Slip-wall BC region', ...
            'LE', 'TE'}, ...
            'Location','best');

    axis equal tight;
    xlabel('x'); ylabel('z');
    title('Slip-wall BC region on C-grid (corrected)');
end
