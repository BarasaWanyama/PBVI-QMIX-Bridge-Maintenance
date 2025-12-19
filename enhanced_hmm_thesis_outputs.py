import pandas as pd
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm, multivariate_normal
import pickle
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

class BridgeHiddenMarkovModel:
    """
    Enhanced Hidden Markov Model for bridge deterioration prediction with comprehensive visualizations
    """
    
    def __init__(self, transition_matrix, states, observation_noise=0.5):
        """
        Initialize HMM with transition matrix from Markov model
        
        Parameters:
        -----------
        transition_matrix : np.array
            Transition probability matrix from stratified Markov model
        states : list
            State names (e.g., ['Critical', 'Poor', 'Fair', 'Good', 'Excellent'])
        observation_noise : float
            Standard deviation of observation noise
        """
        self.transition_matrix = transition_matrix
        self.states = states
        self.n_states = len(states)
        self.observation_noise = observation_noise
        
        # State to numeric mapping for calculations
        self.state_to_numeric = {state: i for i, state in enumerate(states)}
        self.numeric_to_state = {i: state for i, state in enumerate(states)}
        
        # Create observation model (assumes noisy observations of true state)
        self.create_observation_model()
        
        # Initial state distribution (uniform by default)
        self.initial_distribution = np.ones(self.n_states) / self.n_states
        
        # Set up plotting style
        plt.style.use('default')
        sns.set_style("whitegrid")
    
    def create_observation_model(self):
        """
        Create observation model - probability of observing condition given true state
        Assumes noisy observations with Gaussian noise around true state
        """
        self.observation_matrix = np.zeros((self.n_states, self.n_states))
        
        for true_state in range(self.n_states):
            for observed_state in range(self.n_states):
                # Distance between true and observed state
                distance = abs(true_state - observed_state)
                
                # Gaussian probability of observing this state given true state
                prob = norm.pdf(distance, loc=0, scale=self.observation_noise)
                self.observation_matrix[true_state, observed_state] = prob
        
        # Normalize rows to sum to 1
        for i in range(self.n_states):
            row_sum = self.observation_matrix[i, :].sum()
            if row_sum > 0:
                self.observation_matrix[i, :] /= row_sum
    
    def forward_algorithm(self, observations):
        """
        Forward algorithm for HMM inference with improved error handling
        """
        T = len(observations)
        alpha = np.zeros((T, self.n_states))
        
        # Initialize
        obs_idx = self.state_to_numeric.get(observations[0], 0)
        alpha[0, :] = self.initial_distribution * self.observation_matrix[:, obs_idx]
        
        # Normalize to prevent underflow
        alpha[0, :] /= np.sum(alpha[0, :])
        
        # Forward pass
        for t in range(1, T):
            obs_idx = self.state_to_numeric.get(observations[t], 0)
            for j in range(self.n_states):
                alpha[t, j] = np.sum(alpha[t-1, :] * self.transition_matrix[:, j]) * \
                             self.observation_matrix[j, obs_idx]
            
            # Normalize to prevent underflow
            alpha_sum = np.sum(alpha[t, :])
            if alpha_sum > 0:
                alpha[t, :] /= alpha_sum
        
        return alpha
    
    def backward_algorithm(self, observations):
        """
        Backward algorithm for HMM inference with improved error handling
        """
        T = len(observations)
        beta = np.zeros((T, self.n_states))
        
        # Initialize
        beta[T-1, :] = 1.0
        
        # Backward pass
        for t in range(T-2, -1, -1):
            obs_idx = self.state_to_numeric.get(observations[t+1], 0)
            for i in range(self.n_states):
                beta[t, i] = np.sum(beta[t+1, :] * self.transition_matrix[i, :] * 
                                  self.observation_matrix[:, obs_idx])
            
            # Normalize to prevent underflow
            beta_sum = np.sum(beta[t, :])
            if beta_sum > 0:
                beta[t, :] /= beta_sum
        
        return beta
    
    def infer_hidden_states(self, observations):
        """
        Infer hidden (true) states from observations using forward-backward algorithm
        
        Returns:
        --------
        dict : Contains belief states and most likely hidden states
        """
        alpha = self.forward_algorithm(observations)
        beta = self.backward_algorithm(observations)
        
        # Compute posterior probabilities (belief states)
        gamma = alpha * beta
        
        # Normalize
        for t in range(len(observations)):
            gamma_sum = np.sum(gamma[t, :])
            if gamma_sum > 0:
                gamma[t, :] /= gamma_sum
        
        # Most likely state at each time (MAP estimate)
        most_likely_states = [self.numeric_to_state[np.argmax(gamma[t, :])] 
                            for t in range(len(observations))]
        
        return {
            'belief_states': gamma,
            'most_likely_states': most_likely_states,
            'observations': observations,
            'confidence': [np.max(gamma[t, :]) for t in range(len(observations))]
        }
    
    def predict_sequence_with_uncertainty(self, initial_observations, horizon=20, 
                                        n_simulations=1000):
        """
        Predict future sequence with uncertainty quantification
        
        Parameters:
        -----------
        initial_observations : list
            Observed condition states (e.g., ['Excellent', 'Good', 'Fair'])
        horizon : int
            Number of years to predict ahead
        n_simulations : int
            Number of Monte Carlo simulations for uncertainty quantification
            
        Returns:
        --------
        dict : Prediction results with uncertainty bounds
        """
        # Infer current state distribution using observations
        alpha = self.forward_algorithm(initial_observations)
        current_state_probs = alpha[-1, :] / np.sum(alpha[-1, :])
        
        # Run Monte Carlo simulations
        simulation_results = []
        
        for sim in range(n_simulations):
            # Sample initial state
            current_state = np.random.choice(self.n_states, p=current_state_probs)
            
            # Simulate forward
            trajectory = [current_state]
            state = current_state
            
            for step in range(horizon):
                # Sample next state
                state = np.random.choice(self.n_states, p=self.transition_matrix[state, :])
                trajectory.append(state)
            
            simulation_results.append(trajectory)
        
        # Process simulation results
        predictions = self.process_simulation_results(simulation_results, horizon)
        predictions['initial_state_probs'] = current_state_probs
        predictions['initial_observations'] = initial_observations
        
        return predictions
    
    def process_simulation_results(self, simulation_results, horizon):
        """
        Process Monte Carlo simulation results to generate statistics
        """
        n_simulations = len(simulation_results)
        
        if n_simulations == 0:
            raise ValueError("No simulation results to process")
        
        # Convert to numeric for statistics
        numeric_results = np.array(simulation_results)
        
        # Calculate statistics for each time step
        predictions = {
            'horizon': horizon,
            'n_simulations': n_simulations,
            'time_series': [],
            'full_trajectories': numeric_results
        }
        
        for t in range(horizon + 1):
            step_values = numeric_results[:, t]
            
            # Ensure values are within valid range
            step_values = np.clip(step_values, 0, self.n_states - 1)
            
            # Calculate percentiles and statistics
            step_stats = {
                'time': t,
                'mean': np.mean(step_values),
                'std': np.std(step_values),
                'median': np.percentile(step_values, 50),
                'p05': np.percentile(step_values, 5),
                'p10': np.percentile(step_values, 10),
                'p25': np.percentile(step_values, 25),
                'p75': np.percentile(step_values, 75),
                'p90': np.percentile(step_values, 90),
                'p95': np.percentile(step_values, 95),
                'mean_state': self.numeric_to_state.get(int(round(np.mean(step_values))), 'Unknown'),
                'median_state': self.numeric_to_state.get(int(round(np.percentile(step_values, 50))), 'Unknown')
            }
            
            # State probability distribution
            state_counts = np.bincount(step_values.astype(int), minlength=self.n_states)
            state_probs = state_counts / n_simulations
            step_stats['state_distribution'] = {
                self.numeric_to_state[i]: prob for i, prob in enumerate(state_probs)
            }
            
            predictions['time_series'].append(step_stats)
        
        return predictions
    
    def predict_deterioration_curves(self, initial_observations, horizon=20):
        """
        Generate deterioration curves with confidence intervals
        """
        predictions = self.predict_sequence_with_uncertainty(initial_observations, horizon)
        
        # Extract data for plotting
        times = [step['time'] for step in predictions['time_series']]
        means = [step['mean'] for step in predictions['time_series']]
        p25s = [step['p25'] for step in predictions['time_series']]
        p75s = [step['p75'] for step in predictions['time_series']]
        p05s = [step['p05'] for step in predictions['time_series']]
        p95s = [step['p95'] for step in predictions['time_series']]
        
        return {
            'times': times,
            'means': means,
            'p25': p25s,
            'p75': p75s,
            'p05': p05s,
            'p95': p95s,
            'full_predictions': predictions
        }
    
    def calculate_remaining_useful_life(self, initial_observations, failure_threshold=3,
                                      max_horizon=50):
        """
        
        Calculate remaining useful life until reaching failure threshold
    
        Parameters:
        -----------
        initial_observations : list
        Current observed states
        failure_threshold : int
        State index considered as failure
        For best-to-worst ordering (Excellent=0, Critical=4): use 3 for Poor or worse
        For worst-to-best ordering (Critical=0, Excellent=4): use 1 for Poor or worse
        max_horizon : int
        Maximum years to simulate
        """
        n_simulations = 1000
        
        # Infer current state
        alpha = self.forward_algorithm(initial_observations)
        current_state_probs = alpha[-1, :] / np.sum(alpha[-1, :])
        
        rul_results = []
        
        # Determine state ordering
        is_best_to_worst = self.states[0] in ['Excellent', 'Good']
    
        for sim in range(n_simulations):
            # Sample initial state
            current_state = np.random.choice(self.n_states, p=current_state_probs)
        
            # Simulate until failure or max horizon
            state = current_state
            rul = max_horizon  # Default to max if no failure
        
            for step in range(max_horizon):
                # FIXED: Check failure based on state ordering
                if is_best_to_worst:
                    # Best-to-worst: higher indices = worse condition
                    if state >= failure_threshold:
                        rul = step
                        break
                else:
                    # Worst-to-best: lower indices = worse condition
                    if state <= failure_threshold:
                        rul = step
                        break
            
            # Sample next state
            state = np.random.choice(self.n_states, p=self.transition_matrix[state, :])
        
        rul_results.append(rul)
        
        rul_array = np.array(rul_results)
        
        return {
            'mean_rul': np.mean(rul_array),
            'median_rul': np.percentile(rul_array, 50),
            'p25_rul': np.percentile(rul_array, 25),
            'p75_rul': np.percentile(rul_array, 75),
            'p10_rul': np.percentile(rul_array, 10),
            'p90_rul': np.percentile(rul_array, 90),
            'failure_probability_5yr': np.sum(rul_array <= 5) / len(rul_array),
            'failure_probability_10yr': np.sum(rul_array <= 10) / len(rul_array),
            'failure_probability_20yr': np.sum(rul_array <= 20) / len(rul_array),
            'rul_distribution': rul_array,
            'failure_threshold': failure_threshold,
            'initial_observations': initial_observations
        }
    
    def _get_condition_ylabel(self, inverted=False):
        """
        Generate appropriate y-axis label based on state ordering
    
        Parameters:
        -----------
        inverted : bool
        If True, indicates y-axis is inverted (better conditions at top)
        """
        if inverted:
            return f'Condition State ({self.states[0]} at top → {self.states[-1]} at bottom)'
        else:
            return f'Condition State (0={self.states[0]}, {self.n_states-1}={self.states[-1]})'
    
    def plot_deterioration_curves_with_uncertainty(self, initial_observations, horizon=20, 
                                                  save_path=None, title_suffix=""):
        """
        Plot deterioration curves with uncertainty bands - NEW VISUALIZATION!
        """
        curves = self.predict_deterioration_curves(initial_observations, horizon)
        
        plt.figure(figsize=(12, 8))
        
        times = curves['times']
        means = curves['means']
        p05s = curves['p05']
        p25s = curves['p25']
        p75s = curves['p75']
        p95s = curves['p95']
        
        # Plot main curve
        plt.plot(times, means, 'b-', linewidth=3, label='Mean Prediction', alpha=0.8)
        
        # Plot confidence intervals
        plt.fill_between(times, p05s, p95s, alpha=0.2, color='blue', 
                        label='90% Confidence Interval')
        plt.fill_between(times, p25s, p75s, alpha=0.3, color='blue', 
                        label='50% Confidence Interval')
        
        # Plot initial observations
        if len(initial_observations) > 0:
            obs_times = list(range(-len(initial_observations), 0))
            obs_values = [self.state_to_numeric[obs] for obs in initial_observations]
            plt.plot(obs_times + [0], obs_values + [means[0]], 'ro-', 
                    markersize=8, linewidth=2, label='Observed History')
        
        # Formatting
        plt.xlabel('Time (Years)', fontsize=12)
        plt.ylabel(self._get_condition_ylabel(inverted=True), fontsize=12)  # Pass inverted=True
        plt.title(f'Bridge Deterioration Prediction with Uncertainty{title_suffix}', 
                 fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(-0.5, 4.5)
        plt.gca().invert_yaxis()
        
        # Add state labels
        for i, state in enumerate(self.states):
            plt.axhline(y=i, color='gray', linestyle='--', alpha=0.5)
            plt.text(horizon * 0.02, i + 0.1, state, fontsize=10, alpha=0.7)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Deterioration curve saved: {save_path}")
        
        plt.show()
        
        return curves
    
    def plot_state_probability_evolution(self, initial_observations, horizon=20, 
                                       save_path=None, title_suffix=""):
        """
        Plot state probability evolution over time - NEW VISUALIZATION!
        """
        predictions = self.predict_sequence_with_uncertainty(initial_observations, horizon)
        
        # Extract state probabilities over time
        times = [step['time'] for step in predictions['time_series']]
        state_probs = {state: [] for state in self.states}
        
        for step in predictions['time_series']:
            for state in self.states:
                state_probs[state].append(step['state_distribution'][state])
        
        plt.figure(figsize=(14, 10))
        
        # Create stacked area plot
        prob_matrix = np.array([state_probs[state] for state in self.states])
        
        plt.stackplot(times, *prob_matrix, 
                     labels=self.states,
                     colors=['darkred', 'orange', 'gold', 'lightgreen', 'darkgreen'],
                     alpha=0.8)
        
        plt.xlabel('Time (Years)', fontsize=12)
        plt.ylabel('State Probability', fontsize=12)
        plt.title(f'State Probability Evolution Over Time{title_suffix}', 
                 fontsize=14, fontweight='bold')
        plt.legend(loc='center right', bbox_to_anchor=(1.15, 0.5))
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        
        # Add initial observations text
        obs_text = " → ".join(initial_observations)
        plt.text(0.02, 0.98, f'Initial: {obs_text}', transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', 
                facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ State evolution plot saved: {save_path}")
        
        plt.show()
        
        return predictions
    
    def plot_remaining_useful_life_distribution(self, initial_observations, 
                                              failure_threshold=3, max_horizon=50,
                                              save_path=None, title_suffix=""):
        """
        Plot remaining useful life distribution - NEW VISUALIZATION!
        """
        rul_results = self.calculate_remaining_useful_life(
            initial_observations, failure_threshold, max_horizon
        )
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. RUL Distribution Histogram
        axes[0, 0].hist(rul_results['rul_distribution'], bins=30, 
                       color='skyblue', alpha=0.7, edgecolor='black')
        axes[0, 0].axvline(rul_results['mean_rul'], color='red', linestyle='--', 
                          linewidth=2, label=f"Mean: {rul_results['mean_rul']:.1f} years")
        axes[0, 0].axvline(rul_results['median_rul'], color='green', linestyle='--', 
                          linewidth=2, label=f"Median: {rul_results['median_rul']:.1f} years")
        axes[0, 0].set_xlabel('Remaining Useful Life (Years)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('RUL Distribution')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Survival Curve (Probability of surviving beyond time t)
        rul_sorted = np.sort(rul_results['rul_distribution'])
        survival_prob = 1 - np.arange(1, len(rul_sorted) + 1) / len(rul_sorted)
        axes[0, 1].plot(rul_sorted, survival_prob, 'b-', linewidth=2)
        axes[0, 1].set_xlabel('Time (Years)')
        axes[0, 1].set_ylabel('Survival Probability')
        axes[0, 1].set_title('Survival Curve')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim(0, 1)
        
        # 3. Cumulative Failure Probability
        failure_prob = np.arange(1, len(rul_sorted) + 1) / len(rul_sorted)
        axes[1, 0].plot(rul_sorted, failure_prob, 'r-', linewidth=2)
        axes[1, 0].set_xlabel('Time (Years)')
        axes[1, 0].set_ylabel('Cumulative Failure Probability')
        axes[1, 0].set_title('Cumulative Failure Probability')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_ylim(0, 1)
        
        # 4. RUL Statistics Summary
        axes[1, 1].axis('off')
        stats_text = f"""
        RUL Statistics Summary:
        
        Mean RUL: {rul_results['mean_rul']:.1f} years
        Median RUL: {rul_results['median_rul']:.1f} years
        
        Percentiles:
        P10: {rul_results['p10_rul']:.1f} years
        P25: {rul_results['p25_rul']:.1f} years
        P75: {rul_results['p75_rul']:.1f} years
        P90: {rul_results['p90_rul']:.1f} years
        
        Failure Probabilities:
        5 years:  {rul_results['failure_probability_5yr']:.1%}
        10 years: {rul_results['failure_probability_10yr']:.1%}
        20 years: {rul_results['failure_probability_20yr']:.1%}
        
        Initial State: {" → ".join(initial_observations)}
        Failure Threshold: {self.states[failure_threshold]}
        """
        axes[1, 1].text(0.05, 0.95, stats_text, transform=axes[1, 1].transAxes,
                        fontsize=11, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.suptitle(f'Remaining Useful Life Analysis{title_suffix}', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ RUL analysis saved: {save_path}")
        
        plt.show()
        
        return rul_results
    
    def plot_observation_model(self, save_path=None, title_suffix=""):
        """
        Visualize the observation model - NEW VISUALIZATION!
        """
        plt.figure(figsize=(10, 8))
        
        sns.heatmap(self.observation_matrix,
                   xticklabels=self.states,
                   yticklabels=self.states,
                   annot=True,
                   fmt='.3f',
                   cmap='Blues',
                   cbar_kws={'label': 'Observation Probability'})
        
        plt.title(f'HMM Observation Model{title_suffix}\n'
                 f'P(Observed State | True State), Noise σ={self.observation_noise}',
                 fontsize=14, fontweight='bold')
        plt.xlabel('Observed State', fontsize=12)
        plt.ylabel('True State', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Observation model plot saved: {save_path}")
        
        plt.show()
    
    def plot_monte_carlo_trajectories(self, initial_observations, horizon=20, 
                                    n_trajectories=100, save_path=None, title_suffix=""):
        """
        Plot sample Monte Carlo trajectories - NEW VISUALIZATION!
        """
        predictions = self.predict_sequence_with_uncertainty(
            initial_observations, horizon, n_simulations=n_trajectories
        )
        
        plt.figure(figsize=(12, 8))
        
        # Plot individual trajectories
        trajectories = predictions['full_trajectories']
        times = np.arange(horizon + 1)
        
        for i in range(min(n_trajectories, 50)):  # Limit to 50 for visibility
            plt.plot(times, trajectories[i], 'b-', alpha=0.1, linewidth=0.5)
        
        # Plot mean
        means = [step['mean'] for step in predictions['time_series']]
        plt.plot(times, means, 'r-', linewidth=3, label='Mean Trajectory')
        
        # Plot percentiles
        p25s = [step['p25'] for step in predictions['time_series']]
        p75s = [step['p75'] for step in predictions['time_series']]
        plt.fill_between(times, p25s, p75s, alpha=0.3, color='red', 
                        label='25th-75th Percentile')
        
        plt.xlabel('Time (Years)', fontsize=12)
        plt.ylabel('Condition State', fontsize=12)
        plt.title(f'Monte Carlo Simulation Trajectories{title_suffix}\n'
                 f'({n_trajectories} simulations)', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(-0.5, 4.5)
        
        # Add state labels
        for i, state in enumerate(self.states):
            plt.text(horizon * 0.98, i, state, fontsize=10, alpha=0.7, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Monte Carlo trajectories saved: {save_path}")
        
        plt.show()
        
        return predictions


class StratifiedHMMBuilder:
    """
    Enhanced Stratified HMM Builder with comprehensive visualizations and thesis-ready outputs
    """
    
    def __init__(self, markov_models_dict, observation_noise=0.5):
        """
        Initialize with existing stratified Markov models
        """
        self.markov_models = markov_models_dict
        self.observation_noise = observation_noise
        self.hmm_models = {}
        
        print("ENHANCED STRATIFIED HMM BUILDER")
        print("="*50)
        print(f"Input Markov models: {len(markov_models_dict)}")
        print(f"Observation noise: {observation_noise}")
    
    def build_all_hmm_models(self):
        """
        Build HMM models for all strata-components
        """
        print(f"\nBUILDING HMM MODELS FOR ALL STRATA-COMPONENTS")
        print("="*60)
        
        successful_builds = 0
        
        for model_key, markov_model in self.markov_models.items():
            print(f"\n  Building HMM for: {model_key}")
            
            try:
                # Extract transition matrix and states
                transition_matrix = markov_model['transition_matrix']
                states = markov_model['states']
                
                # Create HMM model
                hmm = BridgeHiddenMarkovModel(
                    transition_matrix=transition_matrix,
                    states=states,
                    observation_noise=self.observation_noise
                )
                
                # Store HMM with metadata
                self.hmm_models[model_key] = {
                    'hmm': hmm,
                    'stratum': markov_model['stratum'],
                    'component': markov_model['component'],
                    'transitions_used': markov_model['transitions_used'],
                    'bridges_used': markov_model['bridges_used'],
                    'original_markov': markov_model
                }
                
                successful_builds += 1
                print(f"    ✅ HMM created successfully")
                
            except Exception as e:
                print(f"    ❌ Failed to create HMM: {e}")
        
        print(f"\nHMM MODELS BUILT: {successful_builds}/{len(self.markov_models)}")
        
        return self.hmm_models
    
    def generate_emission_probability_tables(self, output_directory):
        """
        Generate emission probability matrix tables for thesis (Table 4.3 style)
        
        Returns thesis-ready CSV and LaTeX formatted tables
        """
        print(f"\nGENERATING EMISSION PROBABILITY TABLES (THESIS FORMAT)")
        print("="*60)
        
        tables_dir = os.path.join(output_directory, 'thesis_tables')
        os.makedirs(tables_dir, exist_ok=True)
        
        saved_tables = {}
        
        # Generate aggregate emission matrix (averaged across all models)
        all_emission_matrices = []
        
        for model_key, hmm_data in self.hmm_models.items():
            emission_matrix = hmm_data['hmm'].observation_matrix
            all_emission_matrices.append(emission_matrix)
        
        if all_emission_matrices:
            # Average emission matrix
            avg_emission_matrix = np.mean(all_emission_matrices, axis=0)
            
            # Create DataFrame (Table 4.3 format)
            states = list(self.hmm_models.values())[0]['hmm'].states
            
            # Transpose to match thesis format (True State as rows, Observed as columns)
            df_emission = pd.DataFrame(
                avg_emission_matrix,
                index=states,
                columns=[f'Rating {i}' for i in range(len(states)-1, -1, -1)]
            )
            
            # Reorder to match thesis (Excellent, Good, Fair, Poor as rows)
            row_order = ['Excellent', 'Good', 'Fair', 'Poor']
            available_rows = [r for r in row_order if r in df_emission.index]
            if available_rows:
                df_emission = df_emission.loc[available_rows]
            
            # Save as CSV
            csv_path = os.path.join(tables_dir, 'table_4_3_emission_probability_matrix.csv')
            df_emission.to_csv(csv_path, float_format='%.2f')
            saved_tables['emission_matrix_csv'] = csv_path
            print(f"✅ Emission matrix CSV saved: {csv_path}")
            
            # Save as LaTeX
            latex_path = os.path.join(tables_dir, 'table_4_3_emission_probability_matrix.tex')
            with open(latex_path, 'w') as f:
                f.write("% Table 4.3: Emission Probability Matrix - P(Observation | True State)\n")
                f.write("\\begin{table}[htbp]\n")
                f.write("\\centering\n")
                f.write("\\caption{Emission Probability Matrix - P(Observation | True State)}\n")
                f.write("\\label{tab:emission_matrix}\n")
                latex_table = df_emission.to_latex(float_format='%.2f')
                f.write(latex_table)
                f.write("\\end{table}\n")
            saved_tables['emission_matrix_latex'] = latex_path
            print(f"✅ Emission matrix LaTeX saved: {latex_path}")
            
            # Generate individual emission matrices for each model
            for model_key, hmm_data in list(self.hmm_models.items())[:5]:  # Save first 5
                safe_filename = model_key.replace('/', '_').replace('\\', '_')
                emission_matrix = hmm_data['hmm'].observation_matrix
                
                df_individual = pd.DataFrame(
                    emission_matrix,
                    index=states,
                    columns=[f'Rating {i}' for i in range(len(states)-1, -1, -1)]
                )
                
                individual_csv = os.path.join(tables_dir, f'emission_matrix_{safe_filename}.csv')
                df_individual.to_csv(individual_csv, float_format='%.3f')
        
        return saved_tables
    
    def generate_observation_noise_analysis(self, output_directory):
        """
        Generate observation noise parameter analysis for thesis
        """
        print(f"\nGENERATING OBSERVATION NOISE ANALYSIS")
        print("="*60)
        
        tables_dir = os.path.join(output_directory, 'thesis_tables')
        os.makedirs(tables_dir, exist_ok=True)
        
        noise_data = []
        
        for model_key, hmm_data in self.hmm_models.items():
            stratum = hmm_data['stratum']
            component = hmm_data['component']
            noise = hmm_data['hmm'].observation_noise
            
            # Categorize conditions
            condition_category = 'intermediate'
            if 'excellent' in stratum.lower() or 'good' in stratum.lower():
                condition_category = 'extreme'
            elif 'poor' in stratum.lower() or 'critical' in stratum.lower():
                condition_category = 'extreme'
            
            noise_data.append({
                'Model': model_key,
                'Stratum': stratum,
                'Component': component,
                'Observation_Noise_Sigma': noise,
                'Condition_Category': condition_category
            })
        
        df_noise = pd.DataFrame(noise_data)
        
        # Calculate statistics by category
        noise_stats = df_noise.groupby('Condition_Category')['Observation_Noise_Sigma'].agg([
            ('Min', 'min'),
            ('Max', 'max'),
            ('Mean', 'mean'),
            ('Std', 'std')
        ])
        
        # Save full table
        noise_csv = os.path.join(tables_dir, 'observation_noise_parameters.csv')
        df_noise.to_csv(noise_csv, index=False, float_format='%.3f')
        print(f"✅ Observation noise table saved: {noise_csv}")
        
        # Save summary statistics
        stats_csv = os.path.join(tables_dir, 'observation_noise_statistics.csv')
        noise_stats.to_csv(stats_csv, float_format='%.3f')
        print(f"✅ Observation noise statistics saved: {stats_csv}")
        
        return {'noise_table': noise_csv, 'noise_stats': stats_csv}
    
    def generate_hidden_state_inference_report(self, output_directory, n_examples=5):
        """
        Generate hidden state inference examples for thesis validation section
        """
        print(f"\nGENERATING HIDDEN STATE INFERENCE REPORT")
        print("="*60)
        
        reports_dir = os.path.join(output_directory, 'validation_reports')
        os.makedirs(reports_dir, exist_ok=True)
        
        inference_results = []
        
        # Select sample models
        sample_models = list(self.hmm_models.items())[:n_examples]
        
        for model_key, hmm_data in sample_models:
            bridge_hmm = hmm_data['hmm']
            
            # Test scenarios
            test_scenarios = [
                ['Good', 'Fair', 'Fair'],
                ['Fair', 'Poor', 'Poor'],
                ['Excellent', 'Good', 'Fair']
            ]
            
            for scenario in test_scenarios:
                try:
                    inference = bridge_hmm.infer_hidden_states(scenario)
                    
                    result = {
                        'Model': model_key,
                        'Observed_Sequence': ' → '.join(scenario),
                        'Inferred_Sequence': ' → '.join(inference['most_likely_states']),
                        'Avg_Confidence': np.mean(inference['confidence']),
                        'Min_Confidence': np.min(inference['confidence']),
                        'Max_Confidence': np.max(inference['confidence'])
                    }
                    
                    inference_results.append(result)
                except Exception as e:
                    print(f"  ⚠️ Inference failed for {model_key}: {e}")
        
        if inference_results:
            df_inference = pd.DataFrame(inference_results)
            
            inference_csv = os.path.join(reports_dir, 'hidden_state_inference_examples.csv')
            df_inference.to_csv(inference_csv, index=False, float_format='%.3f')
            print(f"✅ Hidden state inference report saved: {inference_csv}")
            
            return inference_csv
        
        return None
    
    def generate_model_validation_report(self, output_directory):
        """
        Generate comprehensive model validation report for thesis section 1.1.2
        """
        print(f"\nGENERATING MODEL VALIDATION REPORT")
        print("="*60)
        
        reports_dir = os.path.join(output_directory, 'validation_reports')
        os.makedirs(reports_dir, exist_ok=True)
        
        validation_data = []
        
        for model_key, hmm_data in self.hmm_models.items():
            bridge_hmm = hmm_data['hmm']
            
            # Calculate validation metrics
            metrics = {
                'Model': model_key,
                'Stratum': hmm_data['stratum'],
                'Component': hmm_data['component'],
                'N_States': bridge_hmm.n_states,
                'Observation_Noise': bridge_hmm.observation_noise,
                'Bridges_Used': hmm_data['bridges_used'],
                'Transitions_Used': hmm_data['transitions_used']
            }
            
            # Calculate emission matrix properties
            emission_matrix = bridge_hmm.observation_matrix
            metrics['Emission_Matrix_Sparsity'] = np.sum(emission_matrix < 0.01) / emission_matrix.size
            metrics['Max_Emission_Prob'] = np.max(emission_matrix)
            metrics['Min_Emission_Prob'] = np.min(emission_matrix[emission_matrix > 0])
            
            # Calculate transition matrix properties
            trans_matrix = bridge_hmm.transition_matrix
            metrics['Transition_Matrix_Sparsity'] = np.sum(trans_matrix < 0.01) / trans_matrix.size
            
            validation_data.append(metrics)
        
        df_validation = pd.DataFrame(validation_data)
        
        # Save validation report
        validation_csv = os.path.join(reports_dir, 'model_validation_report.csv')
        df_validation.to_csv(validation_csv, index=False, float_format='%.4f')
        print(f"✅ Model validation report saved: {validation_csv}")
        
        # Generate summary statistics
        summary_stats = df_validation.describe()
        summary_csv = os.path.join(reports_dir, 'validation_summary_statistics.csv')
        summary_stats.to_csv(summary_csv, float_format='%.4f')
        print(f"✅ Validation summary statistics saved: {summary_csv}")
        
        return {'validation_report': validation_csv, 'validation_summary': summary_csv}
    
    def generate_model_comparison_tables(self, output_directory):
        """
        Generate model comparison tables for thesis
        """
        print(f"\nGENERATING MODEL COMPARISON TABLES")
        print("="*60)
        
        tables_dir = os.path.join(output_directory, 'thesis_tables')
        os.makedirs(tables_dir, exist_ok=True)
        
        comparison_data = []
        
        for model_key, hmm_data in self.hmm_models.items():
            bridge_hmm = hmm_data['hmm']
            
            # Run predictions for standard scenario
            try:
                predictions = bridge_hmm.predict_sequence_with_uncertainty(
                    ['Good', 'Fair'], horizon=10, n_simulations=500
                )
                
                year_5 = predictions['time_series'][5] if len(predictions['time_series']) > 5 else None
                year_10 = predictions['time_series'][10] if len(predictions['time_series']) > 10 else None
                
                comparison = {
                    'Model': model_key,
                    'Stratum': hmm_data['stratum'],
                    'Component': hmm_data['component'],
                    'Year_5_Mean': year_5['mean'] if year_5 else None,
                    'Year_5_Std': year_5['std'] if year_5 else None,
                    'Year_10_Mean': year_10['mean'] if year_10 else None,
                    'Year_10_Std': year_10['std'] if year_10 else None
                }
                
                # Calculate RUL
                rul = bridge_hmm.calculate_remaining_useful_life(['Good', 'Fair'])
                comparison['Mean_RUL'] = rul['mean_rul']
                comparison['Median_RUL'] = rul['median_rul']
                comparison['Failure_Prob_10yr'] = rul['failure_probability_10yr']
                
                comparison_data.append(comparison)
                
            except Exception as e:
                print(f"  ⚠️ Comparison failed for {model_key}: {e}")
        
        if comparison_data:
            df_comparison = pd.DataFrame(comparison_data)
            
            # Save comparison table
            comparison_csv = os.path.join(tables_dir, 'model_comparison_predictions.csv')
            df_comparison.to_csv(comparison_csv, index=False, float_format='%.3f')
            print(f"✅ Model comparison table saved: {comparison_csv}")
            
            # Generate LaTeX version
            latex_path = os.path.join(tables_dir, 'model_comparison_predictions.tex')
            with open(latex_path, 'w') as f:
                f.write("% Model Comparison Table\n")
                f.write("\\begin{table}[htbp]\n")
                f.write("\\centering\n")
                f.write("\\caption{HMM Model Comparison - Prediction Performance}\n")
                f.write("\\label{tab:model_comparison}\n")
                latex_table = df_comparison.to_latex(index=False, float_format='%.3f')
                f.write(latex_table)
                f.write("\\end{table}\n")
            print(f"✅ Model comparison LaTeX saved: {latex_path}")
            
            return {'comparison_csv': comparison_csv, 'comparison_latex': latex_path}
        
        return {}
    
    def create_comprehensive_hmm_visualizations(self, directories, sample_models=3):
        """
        Create comprehensive HMM visualizations - NEW FEATURE!
        """
        print(f"\nCREATING COMPREHENSIVE HMM VISUALIZATIONS")
        print("="*60)
        
        if not self.hmm_models:
            print("❌ No HMM models available for visualization")
            return {}
        
        viz_files = {}
        
        # Create HMM-specific directories
        hmm_viz_dir = os.path.join(directories['visualizations'], 'hmm_visualizations')
        os.makedirs(hmm_viz_dir, exist_ok=True)
        
        # Select sample models for detailed analysis
        sample_keys = list(self.hmm_models.keys())[:sample_models]
        print(f"Creating visualizations for {len(sample_keys)} sample models...")
        
        for model_key in sample_keys:
            print(f"\n📊 Creating visualizations for: {model_key}")
            
            try:
                hmm_data = self.hmm_models[model_key]
                bridge_hmm = hmm_data['hmm']
                
                # Clean filename
                safe_filename = model_key.replace('/', '_').replace('\\', '_')
                model_suffix = f" ({model_key})"
                
                # 1. Observation Model Heatmap
                obs_path = os.path.join(hmm_viz_dir, f'observation_model_{safe_filename}.png')
                bridge_hmm.plot_observation_model(save_path=obs_path, title_suffix=model_suffix)
                viz_files[f'observation_model_{model_key}'] = obs_path
                
                # 2. Deterioration Curves for Different Scenarios
                scenarios = [
                    {'name': 'new_bridge', 'obs': ['Excellent', 'Excellent'], 'title': 'New Bridge'},
                    {'name': 'aging_bridge', 'obs': ['Good', 'Fair'], 'title': 'Aging Bridge'},
                    {'name': 'poor_bridge', 'obs': ['Fair', 'Poor'], 'title': 'Deteriorating Bridge'}
                ]
                
                for scenario in scenarios:
                    curves_path = os.path.join(hmm_viz_dir, 
                                             f'deterioration_{scenario["name"]}_{safe_filename}.png')
                    bridge_hmm.plot_deterioration_curves_with_uncertainty(
                        scenario['obs'], horizon=25, save_path=curves_path,
                        title_suffix=f' - {scenario["title"]}{model_suffix}'
                    )
                    viz_files[f'deterioration_{scenario["name"]}_{model_key}'] = curves_path
                
                # 3. State Evolution
                evolution_path = os.path.join(hmm_viz_dir, f'state_evolution_{safe_filename}.png')
                bridge_hmm.plot_state_probability_evolution(
                    ['Good', 'Fair'], horizon=20, save_path=evolution_path,
                    title_suffix=model_suffix
                )
                viz_files[f'state_evolution_{model_key}'] = evolution_path
                
                # 4. RUL Analysis
                rul_path = os.path.join(hmm_viz_dir, f'rul_analysis_{safe_filename}.png')
                bridge_hmm.plot_remaining_useful_life_distribution(
                    ['Fair', 'Poor'], failure_threshold=3, save_path=rul_path,
                    title_suffix=model_suffix
                )
                viz_files[f'rul_analysis_{model_key}'] = rul_path
                
                # 5. Monte Carlo Trajectories
                mc_path = os.path.join(hmm_viz_dir, f'monte_carlo_{safe_filename}.png')
                bridge_hmm.plot_monte_carlo_trajectories(
                    ['Good', 'Fair'], horizon=15, n_trajectories=100, 
                    save_path=mc_path, title_suffix=model_suffix
                )
                viz_files[f'monte_carlo_{model_key}'] = mc_path
                
                print(f"    ✅ Created 5 visualizations for {model_key}")
                
            except Exception as e:
                print(f"    ❌ Failed to create visualizations for {model_key}: {e}")
        
        # Create HMM overview comparison plots
        viz_files.update(self.create_hmm_comparison_plots(directories))
        
        print(f"\n✅ HMM VISUALIZATIONS COMPLETE")
        print(f"📁 Saved to: {hmm_viz_dir}")
        
        return viz_files
    
    def create_hmm_comparison_plots(self, directories):
        """
        Create comparison plots across different HMM models
        """
        viz_files = {}
        
        if len(self.hmm_models) < 2:
            return viz_files
        
        print("Creating HMM comparison plots...")
        
        hmm_viz_dir = os.path.join(directories['visualizations'], 'hmm_visualizations')
        
        # Compare deterioration rates across models
        plt.figure(figsize=(15, 10))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.hmm_models)))
        
        for i, (model_key, hmm_data) in enumerate(list(self.hmm_models.items())[:8]):
            bridge_hmm = hmm_data['hmm']
            component = hmm_data['component']
            
            # Get deterioration curve for "Good" initial condition
            curves = bridge_hmm.predict_deterioration_curves(['Good', 'Good'], horizon=20)
            
            plt.plot(curves['times'], curves['means'], 
                    color=colors[i], linewidth=2, marker='o', markersize=4,
                    label=f'{component} - {model_key.split("_")[0]}')
        
        plt.xlabel('Time (Years)', fontsize=12)
        plt.ylabel('Expected Condition Score', fontsize=12)
        plt.title('HMM Deterioration Comparison Across Models\n(Starting from Good Condition)', 
                 fontsize=14, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 4)
        
        # Add state boundaries
        for i, state in enumerate(['Critical', 'Poor', 'Fair', 'Good', 'Excellent']):
            plt.axhline(y=i, color='gray', linestyle='--', alpha=0.5)
            plt.text(0.5, i+0.1, state, fontsize=10, alpha=0.7)
        
        plt.tight_layout()
        
        comparison_path = os.path.join(hmm_viz_dir, 'hmm_deterioration_comparison.png')
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        viz_files['hmm_comparison'] = comparison_path
        
        return viz_files
    
    def demonstrate_hmm_predictions(self, sample_models=3):
        """
        Enhanced demonstration with better output formatting
        """
        print(f"\nDEMONSTRATING HMM PREDICTIONS")
        print("="*50)
        
        if not self.hmm_models:
            print("❌ No HMM models available for demonstration")
            return
        
        sample_keys = list(self.hmm_models.keys())[:sample_models]
        print(f"Demonstrating with {len(sample_keys)} sample models...")
        
        for model_key in sample_keys:
            print(f"\n📊 DEMO: {model_key}")
            print("-" * 40)
            
            try:
                hmm_data = self.hmm_models[model_key]
                bridge_hmm = hmm_data['hmm']
                
                # Example prediction scenarios
                scenarios = [
                    {'name': 'New Bridge', 'observations': ['Excellent', 'Excellent']},
                    {'name': 'Aging Bridge', 'observations': ['Good', 'Fair', 'Fair']},
                    {'name': 'Deteriorating Bridge', 'observations': ['Fair', 'Poor']}
                ]
                
                for scenario in scenarios:
                    print(f"\n  Scenario: {scenario['name']}")
                    print(f"  Current observations: {scenario['observations']}")
                    
                    try:
                        # Get predictions
                        predictions = bridge_hmm.predict_sequence_with_uncertainty(
                            scenario['observations'], horizon=10, n_simulations=500
                        )
                        
                        # Show key results
                        if len(predictions['time_series']) > 5:
                            year_5 = predictions['time_series'][5]
                            print(f"  Year 5:  Mean={year_5['mean']:.1f} (±{year_5['std']:.1f}), "
                                 f"P25-P75: {year_5['p25']:.1f}-{year_5['p75']:.1f}")
                        
                        if len(predictions['time_series']) > 10:
                            year_10 = predictions['time_series'][10]
                            print(f"  Year 10: Mean={year_10['mean']:.1f} (±{year_10['std']:.1f}), "
                                 f"P25-P75: {year_10['p25']:.1f}-{year_10['p75']:.1f}")
                        
                        # Calculate RUL
                        rul = bridge_hmm.calculate_remaining_useful_life(scenario['observations'])
                        print(f"  RUL: Mean={rul['mean_rul']:.1f} years, "
                             f"10yr failure prob: {rul['failure_probability_10yr']:.1%}")
                        
                    except Exception as e:
                        print(f"  ❌ Prediction failed: {e}")
                        
            except Exception as e:
                print(f"❌ Failed to demonstrate model {model_key}: {e}")
    
    def save_hmm_models(self, output_directory, output_prefix="florida_hmm_models"):
        """
        Enhanced saving with better organization
        """
        print(f"\nSAVING HMM MODELS")
        print("="*40)
        
        # Create HMM-specific directories
        hmm_models_dir = os.path.join(output_directory, 'hmm_models')
        hmm_summaries_dir = os.path.join(output_directory, 'hmm_summaries')
        
        os.makedirs(hmm_models_dir, exist_ok=True)
        os.makedirs(hmm_summaries_dir, exist_ok=True)
        
        saved_files = {}
        
        # Save individual HMM models
        for model_key, hmm_data in self.hmm_models.items():
            safe_filename = model_key.replace('/', '_').replace('\\', '_')
            
            # Save HMM model
            hmm_file = os.path.join(hmm_models_dir, f"{safe_filename}_hmm.pkl")
            with open(hmm_file, 'wb') as f:
                pickle.dump(hmm_data, f)
        
        print(f"✅ Saved {len(self.hmm_models)} HMM models to {hmm_models_dir}")
        saved_files['hmm_models'] = hmm_models_dir
        
        # Create comprehensive HMM summary
        hmm_summary_data = []
        for model_key, hmm_data in self.hmm_models.items():
            summary_row = {
                'model_key': model_key,
                'stratum': hmm_data['stratum'],
                'component': hmm_data['component'],
                'transitions_used': hmm_data['transitions_used'],
                'bridges_used': hmm_data['bridges_used'],
                'observation_noise': hmm_data['hmm'].observation_noise,
                'n_states': hmm_data['hmm'].n_states,
                'states': str(hmm_data['hmm'].states)
            }
            hmm_summary_data.append(summary_row)
        
        summary_df = pd.DataFrame(hmm_summary_data)
        summary_file = os.path.join(hmm_summaries_dir, f"{output_prefix}_hmm_summary.csv")
        summary_df.to_csv(summary_file, index=False)
        saved_files['hmm_summary'] = summary_file
        
        print(f"✅ HMM summary saved: {summary_file}")
        
        return saved_files


def load_markov_models_from_directory(models_directory):
    """
    Enhanced loading with better error handling
    """
    print(f"LOADING MARKOV MODELS FROM: {models_directory}")
    print("="*50)
    
    markov_models = {}
    
    if not os.path.exists(models_directory):
        raise FileNotFoundError(f"Models directory not found: {models_directory}")
    
    # Get all .pkl files in the directory
    pkl_files = [f for f in os.listdir(models_directory) 
                if f.endswith('.pkl') and not f.endswith('_hmm.pkl')]
    
    if not pkl_files:
        raise ValueError(f"No Markov model files found in {models_directory}")
    
    print(f"Found {len(pkl_files)} model files...")
    
    for filename in pkl_files:
        model_key = filename.replace('.pkl', '')
        
        try:
            file_path = os.path.join(models_directory, filename)
            with open(file_path, 'rb') as f:
                model_data = pickle.load(f)
            
            markov_models[model_key] = model_data
            
        except Exception as e:
            print(f"⚠️  Failed to load {filename}: {e}")
    
    print(f"✅ Loaded {len(markov_models)} Markov models successfully")
    
    return markov_models

def diagnose_markov_state_ordering(markov_models_dict):
    """
    Diagnose the state ordering in Markov models
    """
    print("\n🔍 MARKOV MODEL STATE ORDERING DIAGNOSIS")
    print("="*60)
    
    # Check first model
    first_model_key = list(markov_models_dict.keys())[0]
    first_model = markov_models_dict[first_model_key]
    
    print(f"\nSample Model: {first_model_key}")
    print(f"States: {first_model['states']}")
    print(f"\nTransition Matrix Shape: {first_model['transition_matrix'].shape}")
    print(f"Transition Matrix (first 5x5):")
    print(first_model['transition_matrix'])
    
    # Check diagonal dominance (bridges tend to stay in same state)
    diag_values = np.diag(first_model['transition_matrix'])
    print(f"\nDiagonal values (P(stay in same state)):")
    for i, (state, prob) in enumerate(zip(first_model['states'], diag_values)):
        print(f"  {state}: {prob:.4f}")
    
    # Check deterioration direction
    print(f"\nDETERIORATION DIRECTION CHECK:")
    print("(Movement to adjacent states)")
    for i in range(len(first_model['states']) - 1):
        from_state = first_model['states'][i]
        to_state = first_model['states'][i+1]
        prob_forward = first_model['transition_matrix'][i, i+1]
        prob_backward = first_model['transition_matrix'][i+1, i]
        print(f"  P({from_state} → {to_state}) = {prob_forward:.4f}")
        print(f"  P({to_state} → {from_state}) = {prob_backward:.4f}")
    
    # Determine ordering
    print(f"\nSTATE ORDERING ANALYSIS:")
    if first_model['states'][0] in ['Excellent', 'Good']:
        print(f"⚠️  States are in BEST-TO-WORST order: {first_model['states']}")
        print(f"    (Deterioration = moving to HIGHER indices)")
        print(f"    This means: Excellent=0, Good=1, Fair=2, Poor=3, Critical=4")
        return "best-to-worst"
    elif first_model['states'][0] in ['Critical', 'Poor']:
        print(f"✅ States are in WORST-TO-BEST order: {first_model['states']}")
        print(f"    (Deterioration = moving to LOWER indices)")
        print(f"    This means: Critical=0, Poor=1, Fair=2, Good=3, Excellent=4")
        return "worst-to-best"
    else:
        print(f"❓ Cannot determine ordering from state names: {first_model['states']}")
        return "unknown"

def complete_hmm_implementation(markov_models_dict=None, models_directory=None,
                               observation_noise=0.5, output_directory=None,
                               create_visualizations=True, generate_thesis_outputs=True):
    """
    Complete enhanced HMM implementation workflow with comprehensive visualizations
    and thesis-ready outputs
    """
    
    print("COMPLETE ENHANCED HMM IMPLEMENTATION WITH THESIS OUTPUTS")
    print("="*80)
    
    # Load Markov models if not provided
    if markov_models_dict is None:
        if models_directory is None:
            raise ValueError("Must provide either markov_models_dict or models_directory")
        markov_models_dict = load_markov_models_from_directory(models_directory)
    
    # Build HMM models
    hmm_builder = StratifiedHMMBuilder(markov_models_dict, observation_noise)
    hmm_models = hmm_builder.build_all_hmm_models()
    
    # Demonstrate predictions
    hmm_builder.demonstrate_hmm_predictions(sample_models=3)
    
    # Create comprehensive visualizations
    viz_files = {}
    if create_visualizations and output_directory:
        # Set up directories structure
        directories = {
            'base': output_directory,
            'visualizations': os.path.join(output_directory, 'visualizations')
        }
        os.makedirs(directories['visualizations'], exist_ok=True)
        
        viz_files = hmm_builder.create_comprehensive_hmm_visualizations(
            directories, sample_models=3
        )
    
    # Generate thesis-ready outputs
    thesis_outputs = {}
    if generate_thesis_outputs and output_directory:
        print(f"\n{'='*80}")
        print("GENERATING THESIS-READY OUTPUTS")
        print("="*80)
        
        # Generate emission probability tables (Table 4.3)
        emission_tables = hmm_builder.generate_emission_probability_tables(output_directory)
        thesis_outputs.update(emission_tables)
        
        # Generate observation noise analysis
        noise_analysis = hmm_builder.generate_observation_noise_analysis(output_directory)
        thesis_outputs.update(noise_analysis)
        
        # Generate hidden state inference report
        inference_report = hmm_builder.generate_hidden_state_inference_report(output_directory)
        if inference_report:
            thesis_outputs['inference_report'] = inference_report
        
        # Generate model validation report
        validation_reports = hmm_builder.generate_model_validation_report(output_directory)
        thesis_outputs.update(validation_reports)
        
        # Generate model comparison tables
        comparison_tables = hmm_builder.generate_model_comparison_tables(output_directory)
        thesis_outputs.update(comparison_tables)
    
    # Save models if output directory specified
    saved_files = {}
    if output_directory:
        saved_files = hmm_builder.save_hmm_models(output_directory)
    
    print(f"\n" + "="*80)
    print("🎉 ENHANCED HMM IMPLEMENTATION COMPLETE!")
    print(f"")
    print(f"📊 HMM MODELS CREATED: {len(hmm_models)}")
    
    # Component breakdown
    component_counts = defaultdict(int)
    for model_key in hmm_models.keys():
        if '_' in model_key:
            component = model_key.rsplit('_', 1)[1]
            component_counts[component] += 1
    
    for component, count in component_counts.items():
        print(f"  🔧 {component}: {count} HMM models")
    
    if viz_files:
        print(f"")
        print(f"🎨 VISUALIZATIONS CREATED: {len(viz_files)}")
        print(f"  📈 Deterioration curves with uncertainty bands")
        print(f"  📊 State probability evolution plots")
        print(f"  🔢 Remaining useful life distributions")
        print(f"  🎲 Monte Carlo trajectory samples")
        print(f"  🌡️ Observation model heatmaps")
    
    if thesis_outputs:
        print(f"")
        print(f"📝 THESIS-READY OUTPUTS GENERATED:")
        print(f"  📊 Emission probability matrices (Table 4.3)")
        print(f"  📉 Observation noise parameter analysis")
        print(f"  🔍 Hidden state inference examples")
        print(f"  ✅ Model validation reports")
        print(f"  📈 Model comparison tables")
    
    if saved_files:
        print(f"")
        print(f"💾 MODELS SAVED TO:")
        for file_type, path in saved_files.items():
            print(f"  📁 {file_type}: {path}")
    
    print(f"")
    print(f"🎯 READY FOR THESIS INTEGRATION!")
    print("="*80)
    
    return {
        'hmm_models': hmm_models,
        'hmm_builder': hmm_builder,
        'visualization_files': viz_files,
        'thesis_outputs': thesis_outputs,
        'saved_files': saved_files
    }


def demonstrate_enhanced_hmm_usage():
    """
    Demonstrate the enhanced HMM capabilities
    """
    print("ENHANCED HMM USAGE EXAMPLES WITH THESIS OUTPUTS")
    print("="*50)
    print()
    print("# Complete HMM implementation with thesis-ready outputs")
    print("hmm_results = complete_hmm_implementation(")
    print("    models_directory='florida_markov_models_output/models',")
    print("    observation_noise=0.5,")
    print("    output_directory='florida_markov_models_output',")
    print("    create_visualizations=True,")
    print("    generate_thesis_outputs=True")
    print(")")
    print()
    print("# Thesis outputs will include:")
    print("# - thesis_tables/table_4_3_emission_probability_matrix.csv")
    print("# - thesis_tables/table_4_3_emission_probability_matrix.tex")
    print("# - thesis_tables/observation_noise_parameters.csv")
    print("# - validation_reports/hidden_state_inference_examples.csv")
    print("# - validation_reports/model_validation_report.csv")
    print("# - thesis_tables/model_comparison_predictions.csv")
    print()
    print("# Get specific model and create detailed analysis")
    print("hmm_models = hmm_results['hmm_models']")
    print("bridge_hmm = hmm_models['conventional_medium_coastal_DECK']['hmm']")
    print()
    print("# Create deterioration curves with uncertainty")
    print("bridge_hmm.plot_deterioration_curves_with_uncertainty(")
    print("    initial_observations=['Excellent', 'Good', 'Fair'],")
    print("    horizon=25")
    print(")")


# Example usage and execution
if __name__ == "__main__":
    print("ENHANCED HMM IMPLEMENTATION WITH THESIS-READY OUTPUTS")
    print("="*70)
    print()
    print("NEW THESIS OUTPUT FEATURES:")
    print("✅ Emission probability matrices (Table 4.3 format)")
    print("✅ Observation noise parameter analysis")
    print("✅ Hidden state inference examples")
    print("✅ Model validation reports (Section 1.1.2)")
    print("✅ Model comparison tables")
    print("✅ LaTeX and CSV formatted tables")
    print()
    print("VISUALIZATION FEATURES:")
    print("✅ Deterioration curves with uncertainty bands")
    print("✅ State probability evolution plots")
    print("✅ Remaining useful life distributions")
    print("✅ Monte Carlo trajectory visualization")
    print("✅ Observation model heatmaps")
    print("✅ HMM model comparisons")
    print()
    
    demonstrate_enhanced_hmm_usage()
    
    print("🚀 Ready to generate complete thesis-ready HMM outputs!")   


    # Diagnostic: Load and check state ordering
    print("Loading Markov models for diagnosis...")
    markov_models_dict = load_markov_models_from_directory('my_florida_models_output/models')
    ordering = diagnose_markov_state_ordering(markov_models_dict)
    
    print("\n" + "="*60)
    print("CONTINUING WITH HMM IMPLEMENTATION...")
    print("="*60)
    
    # Run complete HMM implementation (will reload models internally)
    hmm_results = complete_hmm_implementation(
        models_directory='my_florida_models_output/models',  # Pass PATH, not dict
        observation_noise=0.5,
        output_directory='my_florida_models_output',
        create_visualizations=True,
        generate_thesis_outputs=True
    )
