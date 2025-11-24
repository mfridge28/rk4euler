% GRID_AIRFOIL
% Read pre-generated airfoil grid from NACA0012.txt-style file and
% build geometry information (surface normals, airfoil shape, etc.).
%
% Input file format:
%   line 1:  imax  kmax
%   then:    list of all x coordinates in physical space
%   then:    list of all z coordinates in physical space
%
% Output:
%   x(i,k), z(i,k)  : physical coordinates and indexing for computation
%   geom struct     : surface geometry and wall index info

function [x, z, geom] = grid_airfoil(filename)

    % If the user does not specify an input file, the code will
    % default to NACA0012.txt
    if nargin < 1
        filename = 'NACA0012.txt';
    end

    % Open file in read mode and designate file ID "fid". If 
    % MATLAB can't open the file it will give an error
    % that the the chosen file can't be opened

    fid = fopen(filename, 'r');
    if fid < 0
        error('grid_airfoil: cannot open grid file "%s".', filename);
    end

    % Reads the first two integers from the file which we expect
    % to be imax and kmax based on the file format, then assign 
    % the values as imax and kmax

    dims = fscanf(fid, '%d', 2);
    if numel(dims) ~= 2
        fclose(fid);
        error('grid_airfoil: could not read imax,kmax from first line.');
    end
    imax = dims(1);
    kmax = dims(2);

    % Reads all the remaining numbers in the file and calls them data
    
    data = fscanf(fid, '%f');
    fclose(fid);
    
    % there should be an x and a z for each point in physical space
    % so if the number of data points doesn't equal 2*imax*kmax 
    % the code will let you know the format isn't what is expected

    npts = imax * kmax;
    if numel(data) ~= 2*npts
        error('grid_airfoil: expected %d coords, found %d.', 2*npts, numel(data));
    end

    % Assigns the first half of the data points as x coordinates and
    % Assigns the second half of the data points as z coordinates

    x_flat = data(1:npts);
    z_flat = data(npts+1:end);

    % The function "reshape" creates a grid of x(i,k) and z(i,k)
    % because the txt file is written as physical coordinates in 
    % index oder, the already file defines both physical and 
    % computational domains. This tells MATLAB How to interpret it

    x = reshape(x_flat, [imax, kmax]);
    z = reshape(z_flat, [imax, kmax]);

    % Define airfoil inner ring 

    k_wall = 1;              % inner ring location of wall of the airfoil
    x_wall = x(:,k_wall);    % defines x coordinates of inner ring 
    z_wall = z(:,k_wall);    % defines z coordinates of inner ring

    % Tangent along airfoil surface is initialized as a vector of zeroes 

    tx = zeros(imax,1); % x component of airfoil tangent
    tz = zeros(imax,1); % z component of airfoil tangent

    % Uses central differencing to determine the tangent vector at
    % each i index around the airfoil to fill the vector with
    % Then uses forward and backward differencing for ends of index

    for i = 2:imax-1
        tx(i) = 0.5 * (x_wall(i+1) - x_wall(i-1)); 
        tz(i) = 0.5 * (z_wall(i+1) - z_wall(i-1));
    end
    tx(1)    = x_wall(2)      - x_wall(1);      
    tz(1)    = z_wall(2)      - z_wall(1);
    tx(imax) = x_wall(imax)   - x_wall(imax-1);
    tz(imax) = z_wall(imax)   - z_wall(imax-1);

    % tangent vector rotated +90° and then normalized
    nx =  tz;
    nz = -tx;

    mag = sqrt(nx.^2 + nz.^2); % Magnitude length of each vector
    mag(mag == 0) = 1;         % Safeguard against dividing by zero
    nx = nx ./ mag;            % Normalizes vector to unit length
    nz = nz ./ mag;            % Normalizes vector to unit length

    % Ensure normals point outward (away from centroid of airfoil) 
    xc = mean(x_wall);      
    zc = mean(z_wall);
    dot_mean = mean( nx .* (xc - x_wall) + nz .* (zc - z_wall) );
    if dot_mean > 0
        nx = -nx;
        nz = -nz;
    end

    % ----------------- define "airfoil metal" subset -----------------
    % Inner grid ring may include some "extra" points; we define the
    % true airfoil as 0 <= x <= 1 plus a small tolerance to ensure 
    % no parts of airfoil are excluded. 

    tol = 1e-6; 
    is_airfoil = (x_wall >= -tol) & (x_wall <= 1.0 + tol);

    i_airfoil = find(is_airfoil);

    % ----------------- pack geom struct ------------------------------
    % Creates the geom output to be used by rk4euler code
    geom = struct();
    geom.x_wall    = x_wall;
    geom.z_wall    = z_wall;
    geom.nx_wall   = nx;
    geom.nz_wall   = nz;
    geom.imax      = imax;
    geom.kmax      = kmax;
    geom.k_wall    = k_wall;
    geom.k_far     = kmax;
    geom.is_airfoil = is_airfoil;
    geom.i_airfoil  = i_airfoil;
end
