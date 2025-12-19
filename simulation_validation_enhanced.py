import pickle
import numpy as np
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import cdist
from scipy.stats import entropy

# Julia imports
import julia
from julia.api import Julia

# Initialize Julia (use your path)
julia_path = '/Users/sandrahkweziwanyama/Downloads/julia-1.10.10/bin/julia'
jl = Julia(runtime=julia_path, compiled_modules=False)
from julia import Main

# Set up Julia environment
print("Setting up Julia environment...")
Main.eval("""
    using Pkg
    required_packages = ["POMDPs", "POMDPModels", "POMDPTools", "StatsBase"]
    
    for pkg in required_packages
        if !haskey(Pkg.project().dependencies, pkg)
            println("Installing ", pkg, "...")
            Pkg.add(pkg)
        end
    end
    
    using POMDPs
    using POMDPModels
    using POMDPTools
    using StatsBase
    using LinearAlgebra
    using Statistics
""")

def inspect_model_structure(model, max_depth=2, current_depth=0, prefix=""):
    """
    Recursively inspect model structure to find where matrices are
    """
    if current_depth >= max_depth:
        return

    if isinstance(model, dict):
        for key, value in model.items():
            type_str = type(value).__name__
            if isinstance(value, np.ndarray):
                print(f"{prefix}{key}: numpy array, shape={value.shape}")
            elif isinstance(value, (list, tuple)) and len(value) > 0:
                print(f"{prefix}{key}: {type_str}, length={len(value)}")
                if isinstance(value[0], np.ndarray):
                    print(f"{prefix}  └─ Contains arrays, first shape={value[0].shape}")
            elif isinstance(value, dict):
                print(f"{prefix}{key}: dict with keys={list(value.keys())}")
                inspect_model_structure(value, max_depth, current_depth + 1, prefix + "  ")
            else:
                print(f"{prefix}{key}: {type_str}")


def load_pbvi_model(pkl_file_path):
    """
    Load your PBVI model from .pkl file
    """
    print(f"Loading model from: {pkl_file_path}")
    
    with open(pkl_file_path, 'rb') as f:
        model = pickle.load(f)
    
    print("✓ Model loaded successfully!")
    print(f"\nModel Type: {type(model)}")
    
    if isinstance(model, dict):
        print("\nFull Model Structure:")
        inspect_model_structure(model, max_depth=3)
    
    return model

def find_and_load_models(directory):
    """
    Find all .pkl files in a directory
    """
    pkl_files = glob.glob(os.path.join(directory, '*.pkl'))
    
    print(f"Searching directory: {directory}")
    print(f"Found {len(pkl_files)} .pkl files:")
    
    if pkl_files:
        for i, file in enumerate(pkl_files):
            print(f"  [{i}] {os.path.basename(file)}")
    else:
        print("  No .pkl files found!")
    
    return pkl_files

def load_matrices_from_npy(model_key, matrices_dir):
    """
    Load T, O, R matrices from .npy files
    """
    T_path = os.path.join(matrices_dir, f'T_{model_key}.npy')
    O_path = os.path.join(matrices_dir, f'O_{model_key}.npy')
    R_path = os.path.join(matrices_dir, f'R_{model_key}.npy')
    
    try:
        T = np.load(T_path) if os.path.exists(T_path) else None
        O = np.load(O_path) if os.path.exists(O_path) else None
        R = np.load(R_path) if os.path.exists(R_path) else None
        
        if T is not None:
            print(f"✓ Loaded T matrix: shape {T.shape}")
        if O is not None:
            print(f"✓ Loaded O matrix: shape {O.shape}")
        if R is not None:
            print(f"✓ Loaded R matrix: shape {R.shape}")
        
        return T, O, R
    except Exception as e:
        print(f"✗ Error loading matrices: {e}")
        return None, None, None


class PBVIValidator:
    """
    Enhanced validator with PBVI limitation analysis
    """
    
    def __init__(self, python_pbvi_model, T=None, O=None, R=None):
        """
        Initialize validator with model and matrices
        """
        self.python_model = python_pbvi_model
    
        # Extract basic counts
        self.n_states = len(python_pbvi_model['states'])
        self.n_actions = len(python_pbvi_model['actions'])
        self.n_observations = len(python_pbvi_model['observations'])
    
        # Use provided matrices or try to load from model
        if T is not None and O is not None and R is not None:
            self.T = T
            self.O = O
            self.R = R
            print("✓ Using externally provided matrices")
        else:
            self.T = python_pbvi_model.get('transition_matrix')
            self.O = python_pbvi_model.get('observation_matrix')
            self.R = python_pbvi_model.get('reward_matrix')
            
            if self.T is None or self.O is None or self.R is None:
                pbvi_data = python_pbvi_model.get('pbvi_data', {})
                if isinstance(pbvi_data, dict):
                    self.T = self.T or pbvi_data.get('transition_matrix')
                    self.O = self.O or pbvi_data.get('observation_matrix')
                    self.R = self.R or pbvi_data.get('reward_matrix')
        
        self.discount = 0.95
    
        # Get alpha vectors - check pbvi_data first, then fall back to value_function
        pbvi_data = python_pbvi_model.get('pbvi_data', {})

        if pbvi_data and 'alpha_vectors' in pbvi_data:
            # Load from pbvi_data (new format)
            self.alpha_vectors = pbvi_data['alpha_vectors']
            print(f"  ✓ Loaded {len(self.alpha_vectors)} alpha vectors from pbvi_data")
        else:
            # Fall back to old format
            value_function = python_pbvi_model.get('value_function')
            if isinstance(value_function, list):
                self.alpha_vectors = value_function
            elif isinstance(value_function, dict):
                self.alpha_vectors = value_function.get('alpha_vectors', [])
            else:
                self.alpha_vectors = []

        # Get belief points - check pbvi_data first
        if pbvi_data and 'belief_points' in pbvi_data:
            self.belief_points = pbvi_data['belief_points']
            print(f"  ✓ Loaded {len(self.belief_points)} belief points from pbvi_data")
        else:
            self.belief_points = python_pbvi_model.get('belief_points', [])
        if isinstance(self.belief_points, dict):
            self.belief_points = self.belief_points.get('points', [])
    
        # Print extraction summary
        print(f"\nExtracted from model:")
        print(f"  States: {self.n_states}")
        print(f"  Actions: {self.n_actions}")
        print(f"  Observations: {self.n_observations}")
        print(f"  Alpha vectors: {len(self.alpha_vectors) if self.alpha_vectors else 0}")
        print(f"  Belief points: {len(self.belief_points) if self.belief_points else 0}")
        print(f"  Discount: {self.discount}")
    
        # Verify essential data
        if self.T is None or self.O is None or self.R is None:
            raise ValueError("Model missing essential matrices (T, O, or R)")
    
        if not self.alpha_vectors:
            raise ValueError("Model missing alpha vectors")
    
        self.julia_policy = None
        self.limitation_metrics = {}

    # ==========================================
    # PBVI LIMITATION ANALYSIS
    # ==========================================
    
    def analyze_belief_coverage(self):
        """
        LIMITATION 1: Analyze belief point coverage quality
        
        Metrics:
        - Coverage uniformity (entropy)
        - Minimum separation (clustering quality)
        - Reachability from initial conditions
        - Simplex coverage percentage
        """
        print("\n" + "="*70)
        print("ANALYZING BELIEF POINT COVERAGE")
        print("="*70)
        
        if len(self.belief_points) == 0:
            print("⚠ No belief points found in model")
            return {
                'n_beliefs': 0,
                'coverage_quality': 0.0,
                'min_separation': 0.0,
                'avg_separation': 0.0,
                'uniformity_score': 0.0,
                'corner_coverage_pct': 0.0,
                'reachability_score': 0.0
            }
        
        beliefs = np.array(self.belief_points)
        n_beliefs = len(beliefs)
        
        # 1. Minimum separation (clustering metric)
        distances = cdist(beliefs, beliefs, metric='euclidean')
        np.fill_diagonal(distances, np.inf)
        min_separation = np.min(distances)
        avg_separation = np.mean(distances[distances != np.inf])
        
        # 2. Coverage uniformity using entropy
        # Divide belief space into regions and measure distribution
        # Project to simplex coordinates for analysis
        belief_sums = np.sum(beliefs, axis=1)
        uniformity_score = entropy(belief_sums / np.sum(belief_sums))
        
        # 3. Corner coverage (extreme states)
        corner_coverage = 0
        for i in range(self.n_states):
            corner_belief = np.zeros(self.n_states)
            corner_belief[i] = 1.0
            min_dist_to_corner = np.min(cdist([corner_belief], beliefs, metric='euclidean'))
            if min_dist_to_corner < 0.3:  # Threshold for "covers corner"
                corner_coverage += 1
        corner_coverage_pct = (corner_coverage / self.n_states) * 100
        
        # 4. Reachability analysis
        initial_belief = np.zeros(self.n_states)
        initial_belief[0] = 1.0
        reachable_beliefs = self._simulate_reachable_beliefs(initial_belief, 
                                                             n_steps=20, 
                                                             n_samples=100)
        reachable_array = np.array(reachable_beliefs)
        
        # How many belief points are near reachable region?
        near_reachable = 0
        for belief in beliefs:
            min_dist = np.min(cdist([belief], reachable_array, metric='euclidean'))
            if min_dist < 0.2:
                near_reachable += 1
        reachability_score = (near_reachable / n_beliefs) * 100
        
        # Overall coverage quality score
        coverage_quality = (
            0.3 * (min_separation / 0.5) +  # Normalize to 0.5 as good separation
            0.3 * (uniformity_score / 3.0) +  # Normalize to ~3.0 as high entropy
            0.2 * (corner_coverage_pct / 100) +
            0.2 * (reachability_score / 100)
        ) * 100
        
        results = {
            'n_beliefs': n_beliefs,
            'coverage_quality': coverage_quality,
            'min_separation': min_separation,
            'avg_separation': avg_separation,
            'uniformity_score': uniformity_score,
            'corner_coverage_pct': corner_coverage_pct,
            'reachability_score': reachability_score
        }
        
        print(f"\nBelief Coverage Analysis:")
        print(f"  Number of belief points:    {n_beliefs}")
        print(f"  Overall coverage quality:   {coverage_quality:.2f}/100")
        print(f"  Minimum separation:         {min_separation:.4f}")
        print(f"  Average separation:         {avg_separation:.4f}")
        print(f"  Uniformity score (entropy): {uniformity_score:.4f}")
        print(f"  Corner coverage:            {corner_coverage_pct:.1f}%")
        print(f"  Reachability score:         {reachability_score:.1f}%")
        
        if coverage_quality > 70:
            print("\n✓ GOOD - Belief coverage is comprehensive")
        elif coverage_quality > 50:
            print("\n⚠ MODERATE - Belief coverage has gaps")
        else:
            print("\n✗ POOR - Belief coverage is insufficient")
        
        self.limitation_metrics['belief_coverage'] = results
        return results
    
    def _simulate_reachable_beliefs(self, initial_belief, n_steps, n_samples):
        """
        Sample beliefs reachable from initial belief
        """
        reachable = []
        
        for _ in range(n_samples):
            belief = initial_belief.copy()
            for step in range(np.random.randint(1, n_steps)):
                action = np.random.randint(self.n_actions)
                observation = np.random.randint(self.n_observations)
                belief = self._belief_update(belief, action, observation)
            reachable.append(belief)
        
        return reachable
    
    def _belief_update(self, belief, action, observation):
        """
        Bayesian belief update
        """
        # Prediction step: compute predicted belief after action
        predicted_belief = np.zeros(self.n_states)
        for sp in range(self.n_states):
            for s in range(self.n_states):
                predicted_belief[sp] += self.T[action, s, sp] * belief[s]
    
        # Update step: incorporate observation
        updated_belief = np.zeros(self.n_states)
        for sp in range(self.n_states):
            # P(observation | state sp, action)
            obs_prob = self.O[sp, observation]
            updated_belief[sp] = obs_prob * predicted_belief[sp]
    
        # Normalize
        belief_sum = updated_belief.sum()
        if belief_sum > 1e-10:
            updated_belief /= belief_sum
        else:
            # If all probabilities are zero, return uniform distribution
            updated_belief = np.ones(self.n_states) / self.n_states
    
        return updated_belief
    
    def analyze_alpha_vector_quality(self):
        """
        LIMITATION 2: Analyze alpha vector set quality
        
        Metrics:
        - Number of alpha vectors (growth control)
        - Dominance relationships
        - Pareto optimality
        - Value function smoothness
        """
        print("\n" + "="*70)
        print("ANALYZING ALPHA VECTOR QUALITY")
        print("="*70)
        
        if len(self.alpha_vectors) == 0:
            print("⚠ No alpha vectors found")
            return {'n_alphas': 0, 'quality_score': 0.0}
        
        alphas = np.array(self.alpha_vectors)
        # Ensure alphas is 2D array with each row being an alpha vector
        if alphas.ndim == 1:
            alphas = alphas.reshape(-1, self.n_states)
        elif alphas.ndim > 2:
            alphas = alphas.reshape(-1, self.n_states)
        n_alphas = len(alphas)
        
        # 1. Check for dominated alpha vectors (should be minimal)
        dominated_count = 0
        for i, alpha in enumerate(alphas):
            for j, other_alpha in enumerate(alphas):
                if i != j:
                    if np.all(other_alpha >= alpha) and np.any(other_alpha > alpha) and not np.array_equal(other_alpha, alpha):
                        dominated_count += 1
                        break
        
        pareto_optimality = 1.0 - (dominated_count / n_alphas)
        
        # 2. Value function smoothness
        # Generate test beliefs and check value variance
        test_beliefs = [np.random.dirichlet(np.ones(self.n_states)) for _ in range(100)]
        values = []
        for belief in test_beliefs:
            values_for_belief = [np.dot(alpha, belief) for alpha in alphas]
            v = np.max(values_for_belief) if len(values_for_belief) > 0 else 0.0
            values.append(v)
        
        value_variance = np.var(values)
        value_range = np.max(values) - np.min(values)
        smoothness_score = 1.0 / (1.0 + np.sqrt(value_variance) / max(abs(value_range), 1e-6))
        
        # 3. Coverage efficiency (alphas per belief point ratio)
        if len(self.belief_points) > 0:
            efficiency_ratio = n_alphas / len(self.belief_points)
        else:
            efficiency_ratio = n_alphas / 50  # Assume 50 as baseline
        
        # Overall quality score
        quality_score = (
            0.4 * pareto_optimality +
            0.3 * smoothness_score +
            0.3 * min(1.0, 1.0 / efficiency_ratio)  # Prefer fewer alphas
        ) * 100
        
        results = {
            'n_alphas': n_alphas,
            'quality_score': quality_score,
            'dominated_count': dominated_count,
            'pareto_optimality': pareto_optimality,
            'value_variance': value_variance,
            'smoothness_score': smoothness_score,
            'efficiency_ratio': efficiency_ratio
        }
        
        print(f"\nAlpha Vector Analysis:")
        print(f"  Number of alpha vectors:  {n_alphas}")
        print(f"  Overall quality score:    {quality_score:.2f}/100")
        print(f"  Dominated vectors:        {dominated_count} ({dominated_count/n_alphas*100:.1f}%)")
        print(f"  Pareto optimality:        {pareto_optimality:.4f}")
        print(f"  Value variance:           {value_variance:.2f}")
        print(f"  Smoothness score:         {smoothness_score:.4f}")
        print(f"  Efficiency ratio:         {efficiency_ratio:.4f}")
        
        if quality_score > 70:
            print("\n✓ GOOD - Alpha vectors are high quality")
        elif quality_score > 50:
            print("\n⚠ MODERATE - Alpha vector set could be improved")
        else:
            print("\n✗ POOR - Alpha vector quality is suboptimal")
        
        self.limitation_metrics['alpha_quality'] = results
        return results
    
    def analyze_approximation_error(self, n_test_beliefs=200):
        """
        LIMITATION 3: Quantify approximation error vs optimal
        
        Uses Julia's QMDP as upper bound reference
        """
        print("\n" + "="*70)
        print("ANALYZING APPROXIMATION ERROR")
        print("="*70)
        
        if not hasattr(self, 'julia_V') or self.julia_V is None:
            print("⚠ Need Julia solution first - run solve_with_julia_qmdp()")
            return None
        
        # Generate diverse test beliefs
        test_beliefs = []
        
        # Corner beliefs
        for i in range(self.n_states):
            corner = np.zeros(self.n_states)
            corner[i] = 1.0
            test_beliefs.append(corner)
        
        # Random beliefs
        for _ in range(n_test_beliefs - self.n_states):
            belief = np.random.dirichlet(np.ones(self.n_states))
            test_beliefs.append(belief)
        
        # Compute approximation errors
        python_values = []
        optimal_values = []
        errors = []
        
        for belief in test_beliefs:
            # Python PBVI value
            py_val_list = [np.dot(alpha, belief) for alpha in self.alpha_vectors]
            py_val = np.max(py_val_list) if len(py_val_list) > 0 else 0.0
            python_values.append(py_val)
            
            # Optimal value (from Julia QMDP - upper bound)
            optimal_val = np.dot(self.julia_V, belief)
            optimal_values.append(optimal_val)
            
            # Approximation error
            error = abs(optimal_val - py_val)
            errors.append(error)
        
        # Statistics
        mean_error = np.mean(errors)
        max_error = np.max(errors)
        std_error = np.std(errors)
        
        # Relative error
        mean_optimal_value = np.mean(optimal_values)
        relative_error_pct = (mean_error / abs(mean_optimal_value)) * 100
        
        # Quality score (lower error = higher score)
        approximation_quality = max(0, 100 * (1 - relative_error_pct / 10))  # 10% as threshold
        
        results = {
            'mean_absolute_error': mean_error,
            'max_absolute_error': max_error,
            'std_error': std_error,
            'relative_error_pct': relative_error_pct,
            'approximation_quality': approximation_quality,
            'n_test_beliefs': n_test_beliefs
        }
        
        print(f"\nApproximation Error Analysis:")
        print(f"  Test beliefs:              {n_test_beliefs}")
        print(f"  Mean absolute error:       ${mean_error:,.2f}")
        print(f"  Max absolute error:        ${max_error:,.2f}")
        print(f"  Std deviation:             ${std_error:,.2f}")
        print(f"  Relative error:            {relative_error_pct:.2f}%")
        print(f"  Approximation quality:     {approximation_quality:.2f}/100")
        
        if relative_error_pct < 5:
            print("\n✓ EXCELLENT - Approximation is very accurate")
        elif relative_error_pct < 10:
            print("\n✓ GOOD - Approximation quality is acceptable")
        elif relative_error_pct < 20:
            print("\n⚠ MODERATE - Approximation has noticeable errors")
        else:
            print("\n✗ POOR - Approximation error is significant")
        
        self.limitation_metrics['approximation_error'] = results
        return results
    
    # ==========================================
    # ORIGINAL VALIDATION METHODS (PRESERVED)
    # ==========================================

    def setup_julia_pomdp(self):
        """
        Create the SAME POMDP in Julia
        """
        print("\n" + "="*70)
        print("Setting up Julia POMDP...")
        print("="*70)
        
        Main.n_states = self.n_states
        Main.n_actions = self.n_actions
        Main.n_observations = self.n_observations
        Main.T = self.T
        Main.O = self.O
        Main.R = self.R
        Main.discount = self.discount
        
        Main.eval("""
            using POMDPs
            using POMDPModels
            using POMDPTools
            
            struct BridgePOMDP <: POMDP{Int, Int, Int}
                n_states::Int
                n_actions::Int
                n_observations::Int
                T::Array{Float64, 3}
                O::Array{Float64, 2}
                R::Array{Float64, 3}
                discount::Float64
            end
            
            POMDPs.states(p::BridgePOMDP) = 1:p.n_states
            POMDPs.actions(p::BridgePOMDP) = 1:p.n_actions
            POMDPs.observations(p::BridgePOMDP) = 1:p.n_observations
            POMDPs.discount(p::BridgePOMDP) = p.discount
            
            function POMDPs.transition(p::BridgePOMDP, s::Int, a::Int)
                return SparseCat(1:p.n_states, p.T[a, s, :])
            end
            
            function POMDPs.observation(p::BridgePOMDP, a::Int, sp::Int)
                return SparseCat(1:p.n_observations, p.O[sp, :])
            end
            
            function POMDPs.reward(p::BridgePOMDP, s::Int, a::Int, sp::Int, o::Int)
                return p.R[s, a, o]
            end
            
            POMDPs.initialstate(p::BridgePOMDP) = Uniform(1:p.n_states)
            
            pomdp = BridgePOMDP(n_states, n_actions, n_observations, T, O, R, discount)
        """)
        
        print("✓ Julia POMDP created successfully")
    
    def solve_with_julia_qmdp(self, max_iterations=1000):
        """
        Solve with Julia's QMDP solver
        """
        print("\n" + "="*70)
        print(f"Solving with Julia QMDP (max_iter={max_iterations})...")
        print("="*70)
        
        Main.max_iter = max_iterations
        
        Main.eval("""
            using POMDPTools
            
            struct QMDPSolver
                max_iterations::Int
            end
            
            function solve(solver::QMDPSolver, pomdp::BridgePOMDP)
                V = zeros(pomdp.n_states)
                Q = zeros(pomdp.n_states, pomdp.n_actions)
                
                for iter in 1:solver.max_iterations
                    V_old = copy(V)
                    
                    for s in 1:pomdp.n_states
                        for a in 1:pomdp.n_actions
                            r_exp = mean([pomdp.R[s, a, o] for o in 1:pomdp.n_observations])
                            v_exp = sum(pomdp.T[a, s, sp] * V_old[sp] for sp in 1:pomdp.n_states)
                            Q[s, a] = r_exp + pomdp.discount * v_exp
                        end
                        V[s] = maximum(Q[s, :])
                    end
                    
                    if maximum(abs.(V - V_old)) < 1e-6
                        println("Converged at iteration ", iter)
                        break
                    end
                end
                
                return V, Q
            end
            
            solver = QMDPSolver(max_iter)
            V_julia, Q_julia = solve(solver, pomdp)
        """)
        
        self.julia_V = np.array(Main.V_julia)
        self.julia_Q = np.array(Main.Q_julia)
        print("\n✓ Julia QMDP solution complete")
        return self.julia_V
    
    def compare_value_functions(self, test_beliefs=None, n_test=100):
        """
        Compare Python model vs Julia reference
        """
        print("\n" + "="*70)
        print("COMPARING VALUE FUNCTIONS")
        print("="*70)
        
        if not hasattr(self, 'julia_V') or self.julia_V is None:
            print("Error: Run solve_with_julia_qmdp() first!")
            return None
        
        # Extract state values from alpha vectors using corner beliefs only
        python_state_values = np.zeros(self.n_states)

        for state_idx in range(self.n_states):
            # Create corner belief (100% in one state)
            belief_vec = np.zeros(self.n_states)
            belief_vec[state_idx] = 1.0
    
            # Find maximum alpha vector value for this belief
            alpha_values = []
            for alpha in self.alpha_vectors:
                value = np.dot(alpha, belief_vec)
                alpha_values.append(value)
    
            python_state_values[state_idx] = max(alpha_values)

        julia_state_values = self.julia_V
        
        print(f"\nComparing state values:")
        print(f"  Python values: {python_state_values}")
        print(f"  Julia values:  {julia_state_values}")
        
        differences = np.abs(python_state_values - julia_state_values)
        mean_diff = np.mean(differences)
        max_diff = np.max(differences)
        correlation = np.corrcoef(python_state_values, julia_state_values)[0, 1]
        
        print("\n" + "-"*70)
        print("STATE VALUE COMPARISON:")
        print("-"*70)
        for i, state in enumerate(self.python_model['states']):
            print(f"  {state:12s}: Python={python_state_values[i]:12.2f}  "
                  f"Julia={julia_state_values[i]:12.2f}  Diff={differences[i]:10.2f}")
        
        print("\n" + "-"*70)
        print("STATISTICS:")
        print("-"*70)
        print(f"Mean absolute difference:  {mean_diff:.2f}")
        print(f"Max absolute difference:   {max_diff:.2f}")
        print(f"Correlation coefficient:   {correlation:.6f}")
        print(f"Mean Python value:         {np.mean(python_state_values):.2f}")
        print(f"Mean Julia value:          {np.mean(julia_state_values):.2f}")
        
        relative_diff = mean_diff / abs(np.mean(python_state_values)) if np.mean(python_state_values) != 0 else 0
        if correlation > 0.95 and relative_diff < 0.1:
            print("\n✓✓✓ VALIDATION PASSED ✓✓✓")
        elif correlation > 0.90:
            print("\n✓ ACCEPTABLE - Minor differences")
        else:
            print("\n⚠ REVIEW NEEDED - Significant differences")
        
        return {
            'python_values': python_state_values.tolist(),
            'julia_values': julia_state_values.tolist(),
            'mean_diff': mean_diff,
            'max_diff': max_diff,
            'correlation': correlation
        }
    
    def simulate_comparison(self, n_episodes=50, max_steps=100):
        """
        Run simulations comparing policies
        """
        print("\n" + "="*70)
        print("SIMULATION COMPARISON")
        print("="*70)
        
        if not hasattr(self, 'julia_Q') or self.julia_Q is None:
            print("Error: Run solve_with_julia_qmdp() first!")
            return None
        
        initial_belief = np.zeros(self.n_states)
        initial_belief[0] = 1.0
        
        print(f"\nRunning {n_episodes} episodes...")
        
        # Simulate Julia policy
        print("  Simulating Julia policy...")
        Main.n_episodes = n_episodes
        Main.max_steps = max_steps
        Main.initial_belief = initial_belief
        
        Main.eval("""
            using Statistics
            using StatsBase
            
            julia_rewards = Float64[]
            
            for ep in 1:n_episodes
                total_reward = 0.0
                belief = copy(initial_belief)
                
                for step in 1:max_steps
                    q_belief = Q_julia' * belief
                    action = argmax(q_belief)
                    
                    state = sample(1:pomdp.n_states, Weights(belief))
                    obs = 1
                    reward = pomdp.R[state, action, obs]
                    total_reward += (pomdp.discount ^ (step-1)) * reward
                    
                    next_state = sample(1:pomdp.n_states, Weights(pomdp.T[action, state, :]))
                    observation = sample(1:pomdp.n_observations, Weights(pomdp.O[next_state, :]))
                    
                    predicted = zeros(pomdp.n_states)
                    for sp in 1:pomdp.n_states
                        for s in 1:pomdp.n_states
                            predicted[sp] += pomdp.T[action, s, sp] * belief[s]
                        end
                    end
                    
                    updated = pomdp.O[:, observation] .* predicted
                    if sum(updated) > 0
                        belief = updated / sum(updated)
                    else
                        belief = ones(pomdp.n_states) / pomdp.n_states
                    end
                end
                
                push!(julia_rewards, total_reward)
            end
            
            julia_mean = mean(julia_rewards)
            julia_std = std(julia_rewards)
        """)
        
        julia_mean = float(Main.julia_mean)
        julia_std = float(Main.julia_std)
        
        # Simulate Python policy
        print("  Simulating your Python policy...")
        python_rewards = []
        python_policy = self.python_model['policy']
        
        for ep in range(n_episodes):
            total_reward = 0.0
            belief = initial_belief.copy()
            
            for step in range(max_steps):
                most_likely_state = np.argmax(belief)
                action = python_policy[most_likely_state]
                
                state = np.random.choice(self.n_states, p=belief)
                obs = 0
                reward = self.R[state, action, obs]
                total_reward += (self.discount ** step) * reward
                
                next_state = np.random.choice(self.n_states, p=self.T[action, state, :])
                observation = np.random.choice(self.n_observations, p=self.O[next_state, :])
                
                predicted = np.zeros(self.n_states)
                for sp in range(self.n_states):
                    for s in range(self.n_states):
                        predicted[sp] += self.T[action, s, sp] * belief[s]
                
                updated = self.O[:, observation] * predicted
                if updated.sum() > 0:
                    belief = updated / updated.sum()
                else:
                    belief = np.ones(self.n_states) / self.n_states
            
            python_rewards.append(total_reward)
        
        python_mean = np.mean(python_rewards)
        python_std = np.std(python_rewards)
        
        print("\n" + "-"*70)
        print("SIMULATION RESULTS:")
        print("-"*70)
        print(f"{'Metric':<25} {'Your Python':<20} {'Julia Reference':<20}")
        print("-"*70)
        print(f"{'Mean reward:':<25} {python_mean:>18.4f}  {julia_mean:>18.4f}")
        print(f"{'Std deviation:':<25} {python_std:>18.4f}  {julia_std:>18.4f}")
        
        diff_percent = ((python_mean - julia_mean) / abs(julia_mean)) * 100 if julia_mean != 0 else 0
        print(f"\nPerformance difference: {diff_percent:+.2f}%")
        
        if abs(diff_percent) < 5:
            print("✓ EXCELLENT")
        elif abs(diff_percent) < 10:
            print("✓ GOOD")
        else:
            print("⚠ REVIEW")
        
        return {
            'python_mean': python_mean,
            'python_std': python_std,
            'julia_mean': julia_mean,
            'julia_std': julia_std,
            'difference_percent': diff_percent
        }
    
    def full_validation(self, n_test_beliefs=100, n_sim_episodes=50):
        """
        Complete validation with limitation analysis
        """
        print("\n" + "="*70)
        print("FULL ENHANCED VALIDATION")
        print("="*70)
        
        # Setup and solve
        self.setup_julia_pomdp()
        self.solve_with_julia_qmdp()
        
        # Core validation
        value_results = self.compare_value_functions(n_test=n_test_beliefs)
        sim_results = self.simulate_comparison(n_episodes=n_sim_episodes)
        
        # PBVI limitation analysis
        belief_coverage = self.analyze_belief_coverage()
        alpha_quality = self.analyze_alpha_vector_quality()
        approx_error = self.analyze_approximation_error(n_test_beliefs=200)
        
        # Summary
        print("\n" + "="*70)
        print("VALIDATION SUMMARY")
        print("="*70)
        print(f"Value correlation:        {value_results['correlation']:.4f}")
        print(f"Mean value diff:          {value_results['mean_diff']:.2f}")
        print(f"Simulation diff:          {sim_results['difference_percent']:+.2f}%")
        print(f"\nLimitation Analysis:")
        print(f"  Belief coverage:        {belief_coverage['coverage_quality']:.2f}/100")
        print(f"  Alpha quality:          {alpha_quality['quality_score']:.2f}/100")
        print(f"  Approximation quality:  {approx_error['approximation_quality']:.2f}/100")
        
        passed = (value_results['correlation'] > 0.90 and 
                 abs(sim_results['difference_percent']) < 10)
        
        if passed:
            print("\n✓✓✓ OVERALL: VALIDATION PASSED ✓✓✓")
        else:
            print("\n⚠⚠⚠ OVERALL: REVIEW RECOMMENDED ⚠⚠⚠")
        
        # Save comprehensive results
        results_record = {
            'model_key': f"{self.python_model['stratum']}_{self.python_model['component']}",
            'component': self.python_model['component'],
            # Core metrics
            'correlation': value_results['correlation'],
            'mean_value_diff': value_results['mean_diff'],
            'sim_diff_percent': sim_results['difference_percent'],
            'python_mean_reward': sim_results['python_mean'],
            'julia_mean_reward': sim_results['julia_mean'],
            # Limitation metrics
            'n_belief_points': belief_coverage['n_beliefs'],
            'belief_coverage_quality': belief_coverage['coverage_quality'],
            'min_separation': belief_coverage['min_separation'],
            'corner_coverage_pct': belief_coverage['corner_coverage_pct'],
            'n_alpha_vectors': alpha_quality['n_alphas'],
            'alpha_quality_score': alpha_quality['quality_score'],
            'pareto_optimality': alpha_quality['pareto_optimality'],
            'relative_approx_error': approx_error['relative_error_pct'],
            'approx_quality_score': approx_error['approximation_quality'],
            'passed': passed
        }
        
        results_df = pd.DataFrame([results_record])
        csv_path = 'validation_results_enhanced.csv'
        
        if os.path.exists(csv_path):
            results_df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            results_df.to_csv(csv_path, mode='w', header=True, index=False)
        
        print(f"\n✓ Results saved to {csv_path}")
        
        return {
            'value_results': value_results,
            'simulation_results': sim_results,
            'limitation_metrics': self.limitation_metrics,
            'passed': passed
        }


def create_enhanced_visualizations(csv_path='validation_results_enhanced.csv', 
                                   output_dir='validation_plots_enhanced'):
    """
    Create comprehensive visualizations including limitation analysis
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(csv_path):
        print(f"❌ No results file found at {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    print(f"\n{'='*70}")
    print(f"CREATING ENHANCED VALIDATION VISUALIZATIONS")
    print(f"{'='*70}")
    print(f"Loaded {len(df)} validation results\n")
    
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Core Validation: Correlation by Component
    fig, ax = plt.subplots(figsize=(10, 6))
    
    component_corr = df.groupby('component')['correlation'].agg(['mean', 'std', 'count'])
    components = component_corr.index
    means = component_corr['mean']
    stds = component_corr['std']
    
    bars = ax.bar(components, means, yerr=stds, capsize=5, alpha=0.7,
                  color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax.axhline(y=0.95, color='green', linestyle='--', linewidth=2, label='Excellent (>0.95)')
    ax.axhline(y=0.90, color='orange', linestyle='--', linewidth=2, label='Acceptable (>0.90)')
    
    ax.set_ylabel('Value Function Correlation', fontsize=12, fontweight='bold')
    ax.set_xlabel('Bridge Component', fontsize=12, fontweight='bold')
    ax.set_title('PBVI Validation: Correlation by Component', fontsize=14, fontweight='bold')
    ax.set_ylim([0.8, 1.0])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '1_correlation_by_component.png'), dpi=300)
    print("✓ Created: 1_correlation_by_component.png")
    plt.close()
    
    # 2. PBVI Limitation Analysis Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('PBVI Limitation Analysis Dashboard', fontsize=16, fontweight='bold')
    
    # 2a. Belief Coverage Quality
    ax = axes[0, 0]
    coverage_by_comp = df.groupby('component')['belief_coverage_quality'].mean()
    bars = ax.bar(coverage_by_comp.index, coverage_by_comp.values, alpha=0.7,
                  color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax.axhline(y=70, color='green', linestyle='--', linewidth=2, alpha=0.5)
    ax.set_ylabel('Coverage Quality Score', fontsize=10, fontweight='bold')
    ax.set_xlabel('Component', fontsize=10, fontweight='bold')
    ax.set_title('Belief Point Coverage Quality', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}', ha='center', va='bottom')
    
    # 2b. Alpha Vector Quality
    ax = axes[0, 1]
    alpha_by_comp = df.groupby('component')['alpha_quality_score'].mean()
    bars = ax.bar(alpha_by_comp.index, alpha_by_comp.values, alpha=0.7,
                  color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax.axhline(y=70, color='green', linestyle='--', linewidth=2, alpha=0.5)
    ax.set_ylabel('Alpha Quality Score', fontsize=10, fontweight='bold')
    ax.set_xlabel('Component', fontsize=10, fontweight='bold')
    ax.set_title('Alpha Vector Set Quality', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}', ha='center', va='bottom')
    
    # 2c. Approximation Error
    ax = axes[1, 0]
    approx_by_comp = df.groupby('component')['relative_approx_error'].mean()
    bars = ax.bar(approx_by_comp.index, approx_by_comp.values, alpha=0.7,
                  color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax.axhline(y=10, color='orange', linestyle='--', linewidth=2, alpha=0.5, label='10% threshold')
    ax.axhline(y=5, color='green', linestyle='--', linewidth=2, alpha=0.5, label='5% threshold')
    ax.set_ylabel('Relative Error (%)', fontsize=10, fontweight='bold')
    ax.set_xlabel('Component', fontsize=10, fontweight='bold')
    ax.set_title('Approximation Error vs QMDP', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom')
    
    # 2d. Belief Points vs Alpha Vectors
    ax = axes[1, 1]
    for component in df['component'].unique():
        subset = df[df['component'] == component]
        ax.scatter(subset['n_belief_points'], subset['n_alpha_vectors'],
                   s=100, alpha=0.7, label=component)
    
    # Ideal ratio line (1:1)
    max_val = max(df['n_belief_points'].max(), df['n_alpha_vectors'].max())
    ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, label='1:1 ratio')
    
    ax.set_xlabel('Number of Belief Points', fontsize=10, fontweight='bold')
    ax.set_ylabel('Number of Alpha Vectors', fontsize=10, fontweight='bold')
    ax.set_title('Belief Points vs Alpha Vectors', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '2_limitation_analysis_dashboard.png'), dpi=300)
    print("✓ Created: 2_limitation_analysis_dashboard.png")
    plt.close()
    
    # 3. Comprehensive Quality Heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    
    quality_metrics = df[['component', 'correlation', 'belief_coverage_quality',
                           'alpha_quality_score', 'approx_quality_score']].copy()
    
    # Normalize correlation to 0-100 scale
    quality_metrics['correlation'] = quality_metrics['correlation'] * 100
    
    quality_pivot = quality_metrics.groupby('component').mean()
    quality_pivot.columns = ['Correlation', 'Belief Coverage', 'Alpha Quality', 'Approx. Quality']
    
    sns.heatmap(quality_pivot.T, annot=True, fmt='.1f', cmap='RdYlGn',
                vmin=70, vmax=100, ax=ax, cbar_kws={'label': 'Quality Score'},
                linewidths=1, linecolor='black')
    
    ax.set_title('PBVI Quality Metrics Heatmap (All Scores 0-100)', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Component', fontsize=12, fontweight='bold')
    ax.set_ylabel('Quality Metric', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '3_quality_metrics_heatmap.png'), dpi=300)
    print("✓ Created: 3_quality_metrics_heatmap.png")
    plt.close()
    
    # 4. Enhanced Summary Statistics Table
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')
    
    summary_stats = [
        ['Metric', 'Value', 'Assessment'],
        ['', '', ''],
        ['CORE VALIDATION', '', ''],
        ['Total Models Validated', f"{len(df)}", ''],
        ['Mean Correlation', f"{df['correlation'].mean():.4f}", 
         '✓ Excellent' if df['correlation'].mean() > 0.95 else '✓ Good'],
        ['Models > 0.95 Correlation', 
         f"{(df['correlation'] > 0.95).sum()} ({(df['correlation'] > 0.95).sum()/len(df)*100:.1f}%)", ''],
        ['Mean Simulation Diff', f"{df['sim_diff_percent'].mean():.1f}%",
         '✓ Excellent' if abs(df['sim_diff_percent'].mean()) < 5 else '✓ Good'],
        ['', '', ''],
        ['LIMITATION ANALYSIS', '', ''],
        ['Mean Belief Coverage Quality', f"{df['belief_coverage_quality'].mean():.1f}/100",
         '✓ Good' if df['belief_coverage_quality'].mean() > 70 else '⚠ Moderate'],
        ['Mean Belief Points per Model', f"{df['n_belief_points'].mean():.0f}", ''],
        ['Mean Alpha Quality Score', f"{df['alpha_quality_score'].mean():.1f}/100",
         '✓ Good' if df['alpha_quality_score'].mean() > 70 else '⚠ Moderate'],
        ['Mean Alpha Vectors per Model', f"{df['n_alpha_vectors'].mean():.0f}", ''],
        ['Mean Pareto Optimality', f"{df['pareto_optimality'].mean():.4f}",
         '✓ Excellent' if df['pareto_optimality'].mean() > 0.9 else '✓ Good'],
        ['Mean Approx. Error', f"{df['relative_approx_error'].mean():.2f}%",
         '✓ Excellent' if df['relative_approx_error'].mean() < 5 else '✓ Good'],
        ['Mean Corner Coverage', f"{df['corner_coverage_pct'].mean():.1f}%", ''],
    ]
    
    table = ax.table(cellText=summary_stats, cellLoc='left', loc='center',
                     colWidths=[0.5, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(3):
        table[(0, i)].set_facecolor('#4ECDC4')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style section headers
    for row in [1, 2, 8]:
        for col in range(3):
            table[(row, col)].set_facecolor('#f0f0f0')
            if col == 0:
                table[(row, col)].set_text_props(weight='bold')
    
    ax.set_title('Enhanced PBVI Validation Summary', 
                 fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '4_enhanced_summary_statistics.png'), dpi=300)
    print("✓ Created: 4_enhanced_summary_statistics.png")
    plt.close()
    
    # 5. Correlation vs Approximation Error
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = {'DECK': '#FF6B6B', 'SUPERSTRUCTURE': '#4ECDC4', 'SUBSTRUCTURE': '#45B7D1'}
    
    for component in df['component'].unique():
        subset = df[df['component'] == component]
        ax.scatter(subset['correlation'], subset['relative_approx_error'],
                   s=150, alpha=0.7, label=component, 
                   color=colors.get(component, 'gray'),
                   edgecolors='black', linewidth=1)
    
    ax.axvline(x=0.95, color='green', linestyle='--', linewidth=2, alpha=0.5)
    ax.axhline(y=5, color='green', linestyle='--', linewidth=2, alpha=0.5)
    ax.axhline(y=10, color='orange', linestyle='--', linewidth=2, alpha=0.5)
    
    ax.set_xlabel('Correlation with QMDP', fontsize=12, fontweight='bold')
    ax.set_ylabel('Relative Approximation Error (%)', fontsize=12, fontweight='bold')
    ax.set_title('Validation Quality: Correlation vs Approximation Error', 
                 fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '5_correlation_vs_error.png'), dpi=300)
    print("✓ Created: 5_correlation_vs_error.png")
    plt.close()
    
    print(f"\n✓ All enhanced visualizations saved to: {output_dir}/")
    print(f"{'='*70}\n")


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    # Directories
    model_directory = '/Users/sandrahkweziwanyama/Documents/MscComputerScience/1-IU-International-University/Year 2/SemesterFour-Thesis/Model/florida_enhanced_pbvi_output/pomdp_results'
    matrices_directory = '/Users/sandrahkweziwanyama/Documents/MscComputerScience/1-IU-International-University/Year 2/SemesterFour-Thesis/Model/florida_enhanced_pbvi_output/pomdp_results/matrices'
    
    # Find all .pkl files
    pkl_files = find_and_load_models(model_directory)
    
    if pkl_files:
        # Validate ALL models with enhanced analysis
        for idx, pkl_file in enumerate(pkl_files):
            print(f"\n{'='*70}")
            print(f"VALIDATING MODEL {idx+1}/{len(pkl_files)}")
            print(f"{'='*70}")
            print(f"File: {os.path.basename(pkl_file)}")
            print(f"{'='*70}")
        
            # Load model
            model = load_pbvi_model(pkl_file)
        
            # Extract model key
            model_filename = os.path.basename(pkl_file)
            model_key = model_filename.replace('pomdp_model_', '').replace('.pkl', '')
        
            # Load matrices
            print(f"\nLoading matrices for: {model_key}")
            T, O, R = load_matrices_from_npy(model_key, matrices_directory)
        
            if T is not None and O is not None and R is not None:
                # Create enhanced validator
                validator = PBVIValidator(model, T=T, O=O, R=R)
            
                # Run full validation with limitation analysis
                results = validator.full_validation(n_test_beliefs=50, n_sim_episodes=25)
            
                print(f"\n✓ Enhanced validation complete for model {idx+1}/{len(pkl_files)}")
            else:
                print(f"\n✗ Could not load matrices for {model_key}")
        
        print("\n" + "="*70)
        print("GENERATING ENHANCED VISUALIZATIONS")
        print("="*70)
    
        # Generate enhanced visualizations
        results_csv = 'validation_results_enhanced.csv'
        if os.path.exists(results_csv):
            create_enhanced_visualizations(results_csv)
            print("\n✓ Enhanced visualization generation complete!")
        else:
            print(f"\n✗ Could not find {results_csv}")
