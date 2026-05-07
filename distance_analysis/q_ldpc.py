import numpy as np
from scipy.optimize import brentq

def H_q_safe(x, q):
    """Numerically stable q-ary entropy function."""
    # Use np.log1p(-x) instead of np.log(1-x)
    return x * np.log(1/x) - (1-x) * np.log1p(-x) + x * np.log(q-1)

def D_safe(x, x_hat):
    """Numerically stable information divergence."""
    # Rewrite the second term to use log1p for stability when x and x_hat are small
    # ln((1-x)/(1-x_hat)) = ln(1-x) - ln(1-x_hat)
    return x * np.log(x/x_hat) + (1-x) * (np.log1p(-x) - np.log1p(-x_hat))

def rho_z_safe(z_hat, q, d):
    """Numerically stable rho function."""
    # Use log1p to preserve precision for tiny (q-1)*(z_hat**d)
    return np.log1p((q-1) * (z_hat**d))

def zeta_safe(z_hat, q, d):
    """Zeta function with safeguards against mantissa truncation."""
    # If z_hat is so small that the d-1 and d powers underflow the mantissa 
    # relative to 1.0, short-circuit to the mathematical limit.
    limit_threshold = 1e-15 
    if z_hat < limit_threshold:
        return z_hat 
        
    num = z_hat + z_hat**(d-1) + (q-2) * (z_hat**d)
    den = 1.0 + (q-1) * (z_hat**d)
    return num / den

def omega_safe(x, q, c, d):
    z = 1 - (q * x) / (q - 1)
    
    # The root finder needs a tighter tolerance for large q,d
    z_hat = brentq(lambda zh: zeta_safe(zh, q, d) - z, 0, 1, xtol=1e-14)
    x_hat = ((q - 1) / q) * (1 - z_hat)
    
    delta = d * D_safe(x, x_hat) + rho_z_safe(z_hat, q, d)
    return H_q_safe(x, q) + (c / d) * (delta - np.log(q))

def find_normalized_distance(q, c, d):
    """Finds the normalized minimum distance x_0 by solving omega(x) = 0."""
    # The unique root x_0 is guaranteed to be in the interval (0, 1 - 1/q]
    x_max = 1 - 1/q - 1e-12 
    x_min = 1e-12
    
    # Find the root where the growth rate crosses zero
    x_0 = brentq(lambda x: omega_safe(x, q, c, d), x_min, x_max)
    return x_0

if __name__ == "__main__":
    q_val = 2**32
    c_val = 16
    d_val = 128
    
    distance = find_normalized_distance(q_val, c_val, d_val)
    print(f"Normalized minimum distance (x_0) for q={q_val}, c={c_val}, d={d_val} is: {distance:.6f}")