# this script checks whether a given set of parameter produces a random LDPC code with good minimal distance with high  probability

import numpy as np
from scipy.optimize import root_scalar

def normalized_derivative(s, k):
    """
    Computes derivative of mu divided by k
    """
    es = np.exp(s)
    term1 = (1 + es)**(k - 1)
    term2 = (1 - es)**(k - 1)
    numerator = es * (term1 - term2)
    
    term3 = (1 + es)**k
    term4 = (1 - es)**k
    denominator = term3 + term4
    
    return numerator / denominator

def find_s_parameter(k, delta):
    """
    Finds the parameter s for a given k and delta.
    """
    if delta <= 0 or delta >= 0.5:
        raise ValueError("Delta must be in (0, 0.5) for this calculation.")

    def objective(s):
        return normalized_derivative(s, k) - delta

    # Bracketing: s goes to -inf as delta -> 0, s=0 at delta=0.5
    try:
        sol = root_scalar(objective, bracket=[-100.0, 0.0], method='brentq')
        return sol.root
    except ValueError:
        # Fallback for extremely small deltas or numerical edge cases
        sol = root_scalar(objective, bracket=[-500.0, 0.0], method='brentq')
        return sol.root

def entropy(delta):
    """
    Calculates the entropy H(delta) using natural log.
    Formula: -delta * ln(delta) - (1-delta) * ln(1-delta)
    """
    if delta == 0 or delta == 1:
        return 0.0
    return -delta * np.log(delta) - (1 - delta) * np.log(1 - delta)

def calculate_gallager_B(j, k, delta):
    """
    Computes the exponent B_{jk}(delta) as defined in Equation (2.20).
    
    B_{jk}(delta) = (j-1)H(delta) - (j/k)[mu(s) + (k-1)ln2] + j*s*delta
    """
    # 1. Find the optimal s parameter for this delta
    s = find_s_parameter(k, delta)
    
    # 2. Calculate H(delta)
    H_delta = entropy(delta)
    
    # 3. Calculate the mu term: [mu(s) + (k-1)ln2]
    # Using the simplified form from Eq (A.4): ln( 0.5 * ((1+e^s)^k + (1-e^s)^k) )
    es = np.exp(s)
    term_inner = 0.5 * ((1 + es)**k + (1 - es)**k)
    mu_term = np.log(term_inner)
    
    # 4. Combine terms for B
    # Term A: (j-1)H(delta)
    term_A = (j - 1) * H_delta
    
    # Term B: -(j/k)[mu term]
    term_B = -(j / k) * mu_term
    
    # Term C: + j*s*delta
    term_C = j * s * delta
    
    B_value = term_A + term_B + term_C
    
    return B_value, s

if __name__ == "__main__":
    # --- Test Configuration ---
    J_PARAM = 8
    K_PARAM = 64
    DELTA_TARGET = 0.013

    print(f"--- Calculating B_{{{J_PARAM},{K_PARAM}}}({DELTA_TARGET}) ---")

    try:
        b_val, s_val = calculate_gallager_B(J_PARAM, K_PARAM, DELTA_TARGET)
        
        print(f"Parameters:")
        print(f"  j     : {J_PARAM}")
        print(f"  k     : {K_PARAM}")
        print(f"  delta : {DELTA_TARGET}")
        print("-" * 30)
        print(f"Results:")
        print(f"  s parameter : {s_val:.6f}")
        print(f"  B value     : {b_val:.6f}")
        
        # Interpretation check: 
        # For small delta (below the typical minimum distance ratio), B should be positive.
        if b_val > 0:
            print("  Status      : Positive (Expected for small delta)")
        else:
            print("  Status      : Negative or Zero (Delta might be exceeding typical min distance)")

    except Exception as e:
        print(f"Error: {e}")