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


% -------------------- Initialize free-stream Q -------------------------
% Set the entire solution field Q to a uniform freestream state using the
% parameters in PAR

    Q = initialize_flow(par, x);

% -------------------- Time stepping ------------------------------------
    res_hist_abs  = zeros(par.N_iter, 1); % absolute residual (L2 of delta rho)

    % History of global conserved quantities (for conservation diagnostics)
    mass_hist  = zeros(par.N_iter, 1);
    mx_hist    = zeros(par.N_iter, 1);
    mz_hist    = zeros(par.N_iter, 1);
    ener_hist  = zeros(par.N_iter, 1);


    for iter = 1:par.N_iter

        % Save old solution for Q residual
        Q0 = Q;

        % --- compute dt from eigenvalues in physical space ---
        dt = compute_dt(Q0, met, par);

        % -----------------------------------------------------------------
        % Jameson-style 4-stage Runge–Kutta scheme (notes Sec. 4.3)
        % Coefficients match the course notes:
        %   alpha1 = 1/4, alpha2 = 1/3, alpha3 = 1/2, alpha4 = 1
        %
        % In the notes, the stages are written as:
        %   Q^(*)   = Q^n - alpha1 * dt (R^n + D^n)
        %   Q^(**)   = Q^n - alpha2 * dt (R^(*) + D^n)
        %   Q^(***)   = Q^n - alpha3 * dt (R^(**) + D^n)
        %   Q^{n+1} = Q^n - alpha4 * dt (R^(***) + D^n)

        % -----------------------------------------------------------------
        alpha1 = 1/4;
        alpha2 = 1/3;
        alpha3 = 1/2;
        alpha4 = 1;

        % --- Freeze Jameson dissipation at Q^n (D^n) --------------------
        D0 = jameson_viscosity(Q0, par);   % D^n

        % -------- Stage 1 (uses Q^n) ------------------------------------
        R1_inv = compute_inviscid_residual(Q0, met, par);  % R(Q^n)
        R1     = R1_inv + D0;                           % R^n + D^n
        Q1     = Q0 - alpha1 * dt * R1;
        Q1     = apply_bc(Q1, par, geom, met);

        % -------- Stage 2 (uses Q^(*)) ----------------------------------
        R2_inv = compute_inviscid_residual(Q1, met, par);  % R(Q^(*))
        R2     = R2_inv + D0;                           % R^(*) + D^n
        Q2     = Q0 - alpha2 * dt * R2;
        Q2     = apply_bc(Q2, par, geom, met);

        % -------- Stage 3 (uses Q^(**)) ---------------------------------
        R3_inv = compute_inviscid_residual(Q2, met, par);  % R(Q^(**))
        R3     = R3_inv + D0;                           % R^(**) + D^n
        Q3     = Q0 - alpha3 * dt * R3;
        Q3     = apply_bc(Q3, par, geom, met);

        % -------- Stage 4 (uses Q^(***)) --------------------------------
        R4_inv = compute_inviscid_residual(Q3, met, par);  % R(Q^(***))
        R4     = R4_inv + D0;                           % R^(***) + D^n
        Q      = Q0 - alpha4 * dt * R4;                    % Q^{n+1}
        Q      = apply_bc(Q, par, geom, met);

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

        % --------- density residual  ---------------------
        % Compute full RHS dQ/dt = (inviscid + Jameson) at the *current* Q
        
        % Use density component (1) as residual measure
        Rrho = R4(:,:,1);
        
        % L2 norm of residual over the grid (no normalization)
        res_abs = sqrt( mean( Rrho(:).^2 ) );
        res_hist_abs(iter) = res_abs;


        % ---- Global conservation diagnostics (mass, momentum, energy) ----
        % Use Q and the Jacobian J to form integral-like sums
        
        J = met.J;

        rho  = Q(:,:,1);
        rhou = Q(:,:,2);
        rhov = Q(:,:,3);
        E    = Q(:,:,4);

        mass_hist(iter) = sum(sum( rho  .* J ));
        mx_hist(iter)   = sum(sum( rhou .* J ));
        mz_hist(iter)   = sum(sum( rhov .* J ));
        ener_hist(iter) = sum(sum( E    .* J ));

        if par.debug && mod(iter, par.print_every) == 0
            fprintf('Iter %5d : dens-res-ΔQ = %.6e \n', ...
                     iter, res_abs);
        end
    end

    % -------------------- Residual plot  -----------------
    if par.plot_residuals
        it = (1:length(res_hist_abs)).';

        figure;
        semilogy(it, res_hist_abs, '-o', 'DisplayName', 'Density Residual');
        hold on;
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
        [rho, u, v, p, a, M] = primitives_from_Q(Q, par);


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

        % (2) C-grid visualization: i-lines and k-lines
        figure; hold on;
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
        hold off; drawnow;

        % (3) Velocity vector field (quiver plot)
        figure; hold on;
        
        % Subsample to avoid clutter
        skip_i = max(1, round(Ni/40));   % around 40 vectors in i-direction
        skip_k = max(1, round(Nk/40));   % around 40 in k-direction
        
        % Construct subsampled arrays
        x_sub = x(1:skip_i:end, 1:skip_k:end);
        z_sub = z(1:skip_i:end, 1:skip_k:end);
        u_sub = u(1:skip_i:end, 1:skip_k:end);
        v_sub = v(1:skip_i:end, 1:skip_k:end);
        
        % Scale vectors for visual clarity
        Vmag = sqrt(u_sub.^2 + v_sub.^2);
        scale = 0.2 / max(Vmag(:));   % dynamic scaling based on max velocity
        
        quiver(x_sub, z_sub, scale*u_sub, scale*v_sub, 0, 'k');  % no auto-scaling
        hold off;
        drawnow;

        % (4) Computational-space grid visualization
        
        figure; hold on; grid on; box on;
        
        % Construct computational coordinates
        xi  = linspace(0,1,Ni);
        eta = linspace(0,1,Nk);
        
        % Correct orientation: first arg = ξ, second = η
        [XI, ETA] = meshgrid(xi, eta);
        
        % xi-lines (vertical)
        for i = 1:Ni
            plot( XI(:,i), ETA(:,i), 'b-' );
        end
        
        % eta-lines (horizontal)
        for k = 1:Nk
            plot( XI(k,:), ETA(k,:), 'r-' );
        end
        
        xlabel('\xi');
        ylabel('\eta');
        title('Computational Domain Grid (Uniform [0,1]\times[0,1])');
        axis equal tight;

        % (5) Compute and plot Cl from Cp_upper and Cp_lower 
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

        % Flip upper surface to run from TE → LE
        [x_upper, idx_u] = sort(x_upper, 'descend');
        Cp_upper = Cp_upper(idx_u);

        % Lower surface should run TE → LE 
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

function Rinv = compute_inviscid_residual(Q, met, par)
% COMPUTE_INVISICID_RESIDUAL
% Implements Eq. (4.5) from the notes:
%   R_ij = (E_{i+1,j} - E_{i-1,j})/(2Δx)
%        + (F_{i,j+1} - F_{i,j-1})/(2Δy)
% but in (ξ,η) using transformed fluxes Fhat, Ghat and J.

    gamma = par.gamma;
    [Ni, Nk, nvar] = size(Q);

    % --- 1) primitives ---
    rho = Q(:,:,1);
    u   = Q(:,:,2) ./ rho;
    v   = Q(:,:,3) ./ rho;
    E   = Q(:,:,4) ./ rho;
    V2  = u.^2 + v.^2;
    p   = (gamma - 1) .* rho .* (E - 0.5*V2);

    % --- 2) physical fluxes in x,z (E,F in notes) ---
    % E = flux in x-direction, F = flux in z-direction
    Eflux = zeros(Ni, Nk, nvar);
    Fflux = zeros(Ni, Nk, nvar);

    Eflux(:,:,1) = rho .* u;
    Eflux(:,:,2) = rho .* u.^2 + p;
    Eflux(:,:,3) = rho .* u .* v;
    Eflux(:,:,4) = u .* (rho .* E + p);

    Fflux(:,:,1) = rho .* v;
    Fflux(:,:,2) = rho .* u .* v;
    Fflux(:,:,3) = rho .* v.^2 + p;
    Fflux(:,:,4) = v .* (rho .* E + p);

    % --- 3) transform to computational space (Fhat,Ghat) ---
    J     = met.J;
    x_xi  = met.x_xi;
    z_xi  = met.z_xi;
    x_eta = met.x_eta;
    z_eta = met.z_eta;

    Fhat = zeros(Ni, Nk, nvar);
    Ghat = zeros(Ni, Nk, nvar);

    for n = 1:nvar
        Ex = Eflux(:,:,n);
        Fz = Fflux(:,:,n);
        % standard contravariant flux transform
        Fhat(:,:,n) =  Ex .* z_eta - Fz .* x_eta;  % along ξ
        Ghat(:,:,n) = -Ex .* z_xi  + Fz .* x_xi;   % along η
    end

    % --- 4) central differences in ξ and η exactly like Eq. 4.5 ---
    dFhat_dxi  = zeros(Ni, Nk, nvar);
    dGhat_deta = zeros(Ni, Nk, nvar);

    % Δξ = Δη = 1, so denominator is 2
    for n = 1:nvar
        % interior ξ-derivative: (Fhat(i+1,k) - Fhat(i-1,k))/(2Δξ)
        for k = 2:Nk-1
            for i = 2:Ni-1
                dFhat_dxi(i,k,n) = 0.5 * ( Fhat(i+1,k,n) - Fhat(i-1,k,n) );
            end
        end
        % interior η-derivative: (Ghat(i,k+1) - Ghat(i,k-1))/(2Δη)
        for i = 2:Ni-1
            for k = 2:Nk-1
                dGhat_deta(i,k,n) = 0.5 * ( Ghat(i,k+1,n) - Ghat(i,k-1,n) );
            end
        end
    end

    % --- 5) residual R_notes = (1/J)(dFhat/dxi + dGhat/deta)  (Eq. 4.5) ---
    Rinv = (1.0 ./ J) .* (dFhat_dxi + dGhat_deta);

end

% ----------------------------------------------------------------------

function Rv = jameson_viscosity(Q, par)
% JAMESON_VISCOSITY
% Jameson 2nd + 4th difference dissipation in xi and eta.
% Implements the Dx + Dy structure from Eqs. (4.6)–(4.7), using
% par.eps2_xi, par.eps4_xi, par.eps2_eta, par.eps4_eta as the
% mu_2 / mu_4–type coefficients in each direction.

    [Ni, Nk, nvar] = size(Q);

    % Initialize dissipation term added to each variable
    Rv = zeros(Ni, Nk, nvar);

    % "mu2" and "mu4" equivalents from params_airfoil (xi, eta)
    e2x = par.eps2_xi;   % plays role of μ2 in ξ
    e4x = par.eps4_xi;   % plays role of μ4 in ξ
    e2e = par.eps2_eta;  % μ2 in η
    e4e = par.eps4_eta;  % μ4 in η

    % ---------- Compute pressure for ν sensor ----------
    gamma = par.gamma;

    rho = Q(:,:,1);
    u   = Q(:,:,2) ./ rho;
    v   = Q(:,:,3) ./ rho;
    E   = Q(:,:,4) ./ rho;
    V2  = u.^2 + v.^2;
    p   = (gamma - 1) .* rho .* (E - 0.5*V2);

    eps_s = 1e-12;  % avoid divide-by-zero in sensor denominators

    % ---------- ν_x sensor, V2_x and V4_x (ξ-direction) ----------
    nu_x = zeros(Ni, Nk);
    for k = 2:Nk-1
        for i = 2:Ni-1
            num = abs( p(i+1,k) - 2*p(i,k) + p(i-1,k) );
            den =       p(i+1,k) + 2*p(i,k) + p(i-1,k) + eps_s;
            nu_x(i,k) = num / den;
        end
    end

    V2_x = zeros(Ni, Nk);
    V4_x = zeros(Ni, Nk);
    for k = 2:Nk-1
        for i = 2:Ni-1
            % V2 = μ2 * max(ν_{i+1}, ν_i, ν_{i-1})  (Eq. 4.7)
            V2_x(i,k) = e2x * max( [nu_x(i-1,k), nu_x(i,k), nu_x(i+1,k)] );
            % V4 = max(0, μ4 - V2)                  (Eq. 4.7)
            V4_x(i,k) = max(0.0, e4x - V2_x(i,k));
        end
    end

    % ---------- ν_y sensor, V2_y and V4_y (η-direction) ----------
    nu_y = zeros(Ni, Nk);
    for i = 2:Ni-1
        for k = 2:Nk-1
            num = abs( p(i,k+1) - 2*p(i,k) + p(i,k-1) );
            den =       p(i,k+1) + 2*p(i,k) + p(i,k-1) + eps_s;
            nu_y(i,k) = num / den;
        end
    end

    V2_y = zeros(Ni, Nk);
    V4_y = zeros(Ni, Nk);
    for i = 2:Ni-1
        for k = 2:Nk-1
            V2_y(i,k) = e2e * max( [nu_y(i,k-1), nu_y(i,k), nu_y(i,k+1)] );
            V4_y(i,k) = max(0.0, e4e - V2_y(i,k));
        end
    end

    % ---------- Dx contribution (ξ-direction) ----------
    % Second and fourth differences along i at fixed k.
    for n = 1:nvar
        for k = 2:Nk-1
            for i = 3:Ni-2

                % Second-Difference Q_xx
                D2 = Q(i+1,k,n) - 2*Q(i,k,n) + Q(i-1,k,n);

                % Fourth-Difference Q_xxxx
                D4 = Q(i+2,k,n) - 4*Q(i+1,k,n) + 6*Q(i,k,n) ...
                                - 4*Q(i-1,k,n) + Q(i-2,k,n);

                % Dx = V2_x * Q_xx - V4_x * Q_xxxx
                % (same sign convention as your original code)
                Rv(i,k,n) = Rv(i,k,n) + ( V2_x(i,k)*D2 - V4_x(i,k)*D4 );
            end
        end
    end

    % ---------- Dy contribution (η-direction) ----------
    % Second and fourth differences along k at fixed i.
    for n = 1:nvar
        for i = 2:Ni-1
            for k = 3:Nk-2

                % Second-Difference Q_yy
                D2 = Q(i,k+1,n) - 2*Q(i,k,n) + Q(i,k-1,n);

                % Fourth-Difference Q_yyyy
                D4 = Q(i,k+2,n) - 4*Q(i,k+1,n) + 6*Q(i,k,n) ...
                                - 4*Q(i,k-1,n) + Q(i,k-2,n);

                % Dy = V2_y * Q_yy - V4_y * Q_yyyy
                Rv(i,k,n) = Rv(i,k,n) + ( V2_y(i,k)*D2 - V4_y(i,k)*D4 );
            end
        end
    end
end


% ----------------------------------------------------------------------

function Q = apply_bc(Q, par, geom, met)
% APPLY_BC
% Enforces boundary conditions for the airfoil C-grid:
%   (1) Farfield: Dirichlet freestream at k = Nk (outer ring)
%   (2) Wall: slip boundary on the airfoil using
%       V = 0 in body-fitted (ξ,η) coordinates, as in Sec. 4.3.2/4.3.3.

    % ---------------- Freestream reference state -----------------------
    ref     = freestream_ref(par);
    rho_inf = ref.rho_inf;
    u_inf   = ref.u_inf;
    v_inf   = ref.v_inf;
    E_inf   = ref.E_inf;

    [Ni, Nk, ~] = size(Q);
    gamma = par.gamma;

    % ---------------- (1) Farfield Dirichlet BC (k = Nk) ---------------
    for i = 1:Ni
        Q(i,Nk,1) = rho_inf;
        Q(i,Nk,2) = rho_inf * u_inf;
        Q(i,Nk,3) = rho_inf * v_inf;
        Q(i,Nk,4) = rho_inf * E_inf;
    end

    % ---------------- (2) Slip wall via V = 0 in body coords -----------

    wall = geom.k_wall;      % inner ring index (should be 1)
    if wall ~= 1
        error('apply_bc: expected geom.k_wall = 1 for this grid.');
    end

    k_in = wall + 1;         % interior ring just off the wall (k = 2)

    % Metric coefficients on the wall
    J     = met.J;
    x_xi  = met.x_xi;
    z_xi  = met.z_xi;
    x_eta = met.x_eta;
    z_eta = met.z_eta;

    % Only enforce wall BC where the grid coincides with airfoil metal
    i_wall_list = geom.i_airfoil(:);   % indices along k=wall that are airfoil

    for idx = 1:numel(i_wall_list)
        i = i_wall_list(idx);

        % ---- (a) Take interior primitive state at (i, k_in) -----------
        rho_in = Q(i,k_in,1);
        u_in   = Q(i,k_in,2) / rho_in;
        v_in   = Q(i,k_in,3) / rho_in;
        E_in   = Q(i,k_in,4) / rho_in;

        V2_in = u_in^2 + v_in^2;
        p_in  = (gamma - 1.0) * rho_in * (E_in - 0.5*V2_in);

        % ---- (b) Form contravariant velocities U_in, V_in -------------
        % U = u * z_eta - v * x_eta  (tangential to wall, along ξ)
        % V = -u * z_xi + v * x_xi   (normal to wall, along η)
        Jw    = J(i,wall);
        xxi   = x_xi(i,wall);
        zxi   = z_xi(i,wall);
        xeta  = x_eta(i,wall);
        zeta  = z_eta(i,wall);

        U_in =  u_in * zeta - v_in * xeta;
        V_in = -u_in * zxi  + v_in * xxi;   %#ok<NASGU>  % not used explicitly

        % ---- (c) Enforce wall condition: V_w = 0 (flow tangency) ------
        U_w = U_in;    % keep tangential contravariant velocity
        V_w = 0.0;     % set normal contravariant velocity to zero

        % ---- (d) Inverse transform: (U_w, V_w) -> (u_w, v_w) ----------
        % u = (U*x_xi + V*x_eta)/J,   v = (U*z_xi + V*z_eta)/J
        u_w = (U_w * xxi + V_w * xeta) / Jw;
        v_w = (U_w * zxi + V_w * zeta) / Jw;

        % ---- (e) Rebuild energy at wall, preserving pressure ----------
        E_wall = p_in / (rho_in * (gamma - 1.0)) + 0.5 * (u_w^2 + v_w^2);

        % ---- (f) Write conservative vars on the wall ------------------
        Q(i,wall,1) = rho_in;
        Q(i,wall,2) = rho_in * u_w;
        Q(i,wall,3) = rho_in * v_w;
        Q(i,wall,4) = rho_in * E_wall;
    end
    
    % ---------------- (3) Cut Boundary Condition -----------
    
    wall       = geom.k_wall;          % = 1
    k_in       = wall + 1;             % first interior ring (k = 2)
    is_airfoil = geom.is_airfoil(:);   % logical mask along k = wall

    for iL = 1:Ni
        iR = Ni + 1 - iL;              % symmetric partner index

        if iL >= iR
            break;                     % avoid double-processing pairs
        end

        % Only apply cut BC where BOTH points are NOT metal
        if ~is_airfoil(iL) && ~is_airfoil(iR)
            % Average interior states at k = k_in
            Qi_pair = 0.5 * ( Q(iL,k_in,:) + Q(iR,k_in,:) );

            % Set the cut-line values at k = wall to this average
            Q(iL,wall,:) = Qi_pair;
            Q(iR,wall,:) = Qi_pair;
        end
    end
end

% ----------------------------------------------------------------------

function ref = freestream_ref(par)
    gamma   = par.gamma;
    rho_inf = par.rho_inf;
    M_inf   = par.M_inf;
    alpha   = par.alpha_deg * pi/180;

    a_inf = 1.0;                  
    u_inf = M_inf * cos(alpha);
    v_inf = M_inf * sin(alpha);
    p_inf = 1 / gamma;
    E_inf = (p_inf / (gamma - 1.0)) + 0.5 * rho_inf* (u_inf^2 + v_inf^2);
    q_inf = 0.5 * rho_inf * M_inf^2;

    ref.gamma   = gamma;
    ref.rho_inf = rho_inf;
    ref.M_inf   = M_inf;
    ref.alpha   = alpha;
    ref.a_inf   = a_inf;
    ref.u_inf   = u_inf;
    ref.v_inf   = v_inf;
    ref.p_inf   = p_inf;
    ref.E_inf   = E_inf;
    ref.q_inf   = q_inf;
end

