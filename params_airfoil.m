% PARAMS_AIRFOIL 
% This code defines the inputs for flow parameters to be used by 
% rk4euler_airfoil
% Output: par is list of input parameters

function par = params_airfoil()

    % Ratio of specific heats (C_p/C_v) 
    par.gamma      = 1.4; % 1.4 is standard value for air

    % Freestream conditions at farfield (nondimensional)
    par.M_inf      = 0.63; % Mach number
    par.alpha_deg  = 4.0; % Angle of Attack (Start with 0deg)
    par.rho_inf    = 1.0;  % Density of medium (DON'T CHANGE!)

    % Time marching
    par.CFL        = 0.8;   % Courant Number
    par.N_iter     = 1000; % Maximum number of rk4 iterations

    % --- Jameson viscosity (WW2/WW4 rule from original FORTRAN) ---
    if par.M_inf < 0.7
        % Subsonic settings
        par.eps2_xi  = 0.00;   % WW2x (0.00)
        par.eps2_eta = 0.00;   % WW2z (0.00)
        par.eps4_xi  = 0.03;   % WW4x (0.03)
        par.eps4_eta = 0.03;   % WW4z (0.03)
    else
        % Transonic settings
        par.eps2_xi  = 0.02;   % WW2x
        par.eps2_eta = 0.01;   % WW2z
        par.eps4_xi  = 0.05;   % WW4x
        par.eps4_eta = 0.05;   % WW4z
    end

    % Debug choices
    par.debug             = true; % Extra debug printouts
    par.print_every       = 100;  % How often to print data if printed
    par.plot_residuals    = true; % Plot residuals
    par.plot_debug        = true; % Print Debug plots
    par.plot_conservation = true; % Plot conservation

end
