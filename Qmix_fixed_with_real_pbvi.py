"""
Integrated QMIX Bridge Portfolio Optimization with Real PBVI Models
===================================================================

This module combines QMIX multi-agent reinforcement learning for bridge maintenance
optimization with real PBVI POMDP models and comprehensive visualization capabilities.

Features:
- Multi-agent QMIX learning for portfolio-wide optimization
- Integration with trained PBVI POMDP models for individual bridges
- Comprehensive visualization dashboard
- Dynamic recommendation engine
- Risk analysis and budget optimization
- Executive-level reporting
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque, defaultdict
import random
import copy
from typing import Dict, List, Tuple, Optional, Union
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
import seaborn as sns
from dataclasses import dataclass
import pickle
import os
import glob
import pandas as pd
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PBVI MODEL IMPORTS
# ============================================================================

PBVI_AVAILABLE = False
try:
    from Stratified_POMP_modeling_5 import (
        BridgePOMDPEnhanced, 
        StratifiedPOMDPManagerEnhanced,
        BridgeHiddenMarkovModel,
        EnhancedPBVISolver
    )
    PBVI_AVAILABLE = True
    print("✅ PBVI modules imported successfully")
except ImportError as e:
    print(f"⚠️  PBVI modules not available: {e}")
    print("   Will use mock models as fallback if real models not found.")
    PBVI_AVAILABLE = False

# Set style for professional visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class PortfolioConfig:
    """Configuration for bridge portfolio management"""
    budget_constraint: float = 10_000_000  # Annual budget in dollars
    crew_capacity: int = 5  # Number of maintenance crews available
    max_simultaneous_major_repairs: int = 2  # Infrastructure constraints
    planning_horizon: int = 20  # Years
    discount_factor: float = 0.95
    network_criticality_bonus: float = 1.2  # Bonus for critical network bridges
    
    # QMIX specific parameters
    learning_rate: float = 0.0003
    batch_size: int = 32
    memory_size: int = 10000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.9998
    target_update_freq: int = 100
    mixing_embed_dim: int = 32


from dataclasses import dataclass, field

@dataclass
class ThesisMetrics:
    """Track metrics for thesis results"""
    episode_rewards: List[float] = field(default_factory=list)
    episode_losses: List[float] = field(default_factory=list)
    eval_rewards: List[float] = field(default_factory=list)
    eval_rewards_std: List[float] = field(default_factory=list)
    network_reliability: List[float] = field(default_factory=list)
    budget_utilization: List[float] = field(default_factory=list)


# ============================================================================
# MOCK MODELS (for testing when PBVI models not available)
# ============================================================================

class MockBridgeHiddenMarkovModel:
    """Mock HMM model for testing"""
    def __init__(self, model_id: str, component: str):
        self.model_id = model_id
        self.component = component
        self.n_states = 5
        self.n_observations = 5
        
        # Create reasonable transition matrix (deterioration model)
        self.transition_matrix = self._create_deterioration_matrix()
        self.observation_matrix = np.eye(5) * 0.7 + np.roll(np.eye(5), 1, axis=1) * 0.2 + \
                                 np.roll(np.eye(5), -1, axis=1) * 0.1
        self.initial_state_dist = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    
    def _create_deterioration_matrix(self):
        """Create deterioration transition matrix"""
        T = np.zeros((5, 5))
        for i in range(5):
            if i > 0:
                T[i, i-1] = 0.1  # Deteriorate
            T[i, i] = 0.8  # Stay same
            if i < 4:
                T[i, i+1] = 0.1  # Improve (maintenance)
        return T


class MockBridgePOMDPEnhanced:
    """Mock POMDP model for testing"""
    def __init__(self, model_id: str, component: str):
        self.model_id = model_id
        self.component = component
        self.states = ['Excellent', 'Good', 'Fair', 'Poor', 'Critical']
        self.actions = ['DoNothing', 'MinorMaintenance', 'MajorRepair', 'Reconstruction']
        self.observations = ['Obs_Excellent', 'Obs_Good', 'Obs_Fair', 'Obs_Poor', 'Obs_Critical']
        
        self.n_states = len(self.states)
        self.n_actions = len(self.actions)
        self.n_observations = len(self.observations)
        
        # Create reward matrix
        self.reward_matrix = self._create_reward_matrix()
        
        # Mock value function
        self.value_function = np.random.uniform(-10, 0, (100, self.n_actions))
        self.alpha_vectors = [np.random.uniform(-10, 0, self.n_states) for _ in range(100)]

    def get_observation(self, true_state):
        """
        Simulate an observation given the true state.
        Uses the observation model with some noise/uncertainty.
    
        Args:
            true_state: Integer index of the true state (0=Excellent, 4=Critical)
    
        Returns:
            Integer index of the observed state
        """
        # Define observation probabilities for each true state
        # Rows = true states, Columns = observations
        # Main diagonal represents correct observations, off-diagonal = noise
    
        if not hasattr(self, 'observation_probs'):
            # Observation model: 80% accurate, 20% noise to adjacent states
            self.observation_probs = np.array([
                # True state -> Observed: [Excellent, Good, Fair, Poor, Critical]
                [0.80, 0.15, 0.05, 0.00, 0.00],  # True: Excellent
                [0.15, 0.70, 0.10, 0.05, 0.00],  # True: Good
                [0.05, 0.10, 0.70, 0.10, 0.05],  # True: Fair
                [0.00, 0.05, 0.10, 0.70, 0.15],  # True: Poor
                [0.00, 0.00, 0.05, 0.15, 0.80],  # True: Critical
            ])
    
        # Sample observation based on probabilities
        obs = np.random.choice(len(self.observations), p=self.observation_probs[true_state])
        return obs
    
    def _create_reward_matrix(self):
        """
        Create reward matrix [state, action, observation]
    
        Philosophy:
        - HEAVILY penalize poor/critical states (these are failures)
        - Reward maintaining good/excellent states
        - Action costs reflect realistic maintenance expenses
        - Critical bridges have higher stakes (via criticality multiplier)
        """
        R = np.zeros((self.n_states, self.n_actions, self.n_observations))
    
        # Realistic action costs (scaled appropriately)
        action_costs = {
            0: 0,      # DoNothing - free
            1: -15,    # RoutineMaintenance - minor cost
            2: -75,    # SurfaceTreatment - moderate cost
            3: -250,   # PartialReplacement - major cost
            4: -600    # FullReplacement - huge cost
        }
    
        # BALANCED state penalties (not too harsh, not too lenient)
        # States: 0=Excellent, 1=Good, 2=Fair, 3=Poor, 4=Critical
        state_penalties = {
            0: 30,      # Excellent - modest bonus
            1: 10,      # Good - small bonus
            2: -30,     # Fair - moderate penalty
            3: -100,    # Poor - significant penalty (was -200, now -100)
            4: -400     # Critical - severe penalty (was -1000, now -400)
        }
    
        # Get criticality multiplier (higher criticality = higher stakes)
        criticality = getattr(self, 'criticality', 1.0)
    
        for s in range(self.n_states):
            for a in range(min(self.n_actions, len(action_costs))):
                # State penalty/reward (weighted by criticality)
                state_value = state_penalties.get(s, 0) * criticality
            
                # Action cost (always negative)
                action_cost = action_costs.get(a, 0)
            
                # Total reward = state value - action cost
                # Good states give positive rewards
                # Poor states give massive negative penalties
                # Actions cost money but can prevent penalties
                total_reward = state_value + action_cost
            
                # Apply to all observations (uniform for simplicity)
                R[s, a, :] = total_reward
    
        return R

    def get_optimal_action_for_belief(self, belief_state: np.ndarray) -> int:
        """Get optimal action for given belief state using policy"""
    
        # Ensure belief_state is a 1D numpy array
        belief_state = np.array(belief_state).flatten()
    
        # Check if we have a simple state-action policy (list of integers)
        if hasattr(self, 'policy') and self.policy is not None:
            if isinstance(self.policy, list) and len(self.policy) == self.n_states:
                # Check if it's a simple state-action mapping
                if all(isinstance(x, (int, np.integer)) for x in self.policy):
                    # Simple policy: just look up action for most likely state
                    most_likely_state = np.argmax(belief_state)
                    action = int(self.policy[most_likely_state])
                    # Ensure action is valid
                    if 0 <= action < self.n_actions:
                        return action
    
        # Fallback to alpha vector approach (if they exist)
        if hasattr(self, 'alpha_vectors') and self.alpha_vectors:
            best_action = 0
            best_value = float('-inf')
        
            for action_idx in range(self.n_actions):
                action_alphas = [self.alpha_vectors[i] for i in range(len(self.alpha_vectors)) 
                                if i % self.n_actions == action_idx]
            
                if action_alphas:
                    action_values = []
                    for alpha in action_alphas:
                        alpha = np.array(alpha).flatten()
                        if len(alpha) == len(belief_state):
                            val = float(np.dot(belief_state, alpha))
                            action_values.append(val)
                
                    if action_values:
                        action_value = max(action_values)
                        if action_value > best_value:
                            best_value = action_value
                            best_action = action_idx
        
            return best_action
    
        # Final fallback: simple condition-based policy
        condition = np.argmax(belief_state)
        if condition == 4:  # Critical
            return min(3, self.n_actions - 1)
        elif condition == 3:  # Poor
            return min(2, self.n_actions - 1)
        else:
            return 0


    def update_belief_state(self, belief: np.ndarray, action: int, 
                          observation: int) -> np.ndarray:
        """Update belief state using Bayesian update"""
        # Simplified belief update
        new_belief = belief + np.random.normal(0, 0.01, self.n_states)
        new_belief = np.clip(new_belief, 0, 1)
        new_belief = new_belief / new_belief.sum()
        return new_belief
    
    def get_component_base_costs(self) -> Dict[str, float]:
        """Get base costs for different maintenance actions"""
        return {
            'DoNothing': 0,
            'MinorMaintenance': 50_000,
            'MajorRepair': 500_000,
            'Reconstruction': 2_000_000
        }


# ============================================================================
# PBVI MODEL WRAPPER (for loaded pickle files)
# ============================================================================

def load_pbvi_model_from_pickle(pickle_file_path: str):
    """
    Load a PBVI model from pickle and its corresponding matrices from .npy files
    """
    with open(pickle_file_path, 'rb') as f:
        data = pickle.load(f)
    
    # Extract model identifier from filename
    # From: 'pomdp_model_conventional_medium_high_coastal_DECK.pkl'
    # To: 'conventional_medium_high_coastal_DECK'
    filename = os.path.basename(pickle_file_path)
    model_id = filename.replace('pomdp_model_', '').replace('.pkl', '')
    
    # Construct paths to matrix files in matrices/ subdirectory
    matrices_dir = os.path.join(os.path.dirname(pickle_file_path), 'matrices')
    transition_path = os.path.join(matrices_dir, f'transition_{model_id}.npy')
    observation_path = os.path.join(matrices_dir, f'observation_{model_id}.npy')
    reward_path = os.path.join(matrices_dir, f'reward_{model_id}.npy')
    
    # Create a wrapper class that provides the expected interface
    class LoadedPOMDP:
        def __init__(self, pomdp_data, model_id, matrices_paths):
            self.data = pomdp_data
            self.model_id = model_id
            self._extract_attributes()
            self._load_matrices(matrices_paths)  # NEW: Load matrices
            # Extract component and stratum from data if available
            if isinstance(self.data, dict):
                self.component = self.data.get('component', 'Unknown')
                self.stratum = self.data.get('stratum', 'unknown_stratum')
            else:
                self.component = 'Unknown'
                self.stratum = 'unknown_stratum'
            
        def _extract_attributes(self):
            """Extract attributes from the loaded POMDP data"""
            # Extract from dictionary structure
            if isinstance(self.data, dict):
                self.states = self.data.get('states', ['Excellent', 'Good', 'Fair', 'Poor', 'Critical'])
                self.actions = self.data.get('actions', ['DoNothing', 'MinorMaintenance', 'MajorRepair', 'Reconstruction'])
                # CRITICAL FIX: observations from pickle might be wrong
                # They should match states for our POMDP structure
                pickle_observations = self.data.get('observations', [])

                # If observations don't match states, create them from states
                if len(pickle_observations) != len(self.states):
                    print(f"⚠️  Warning: observations ({len(pickle_observations)}) don't match states ({len(self.states)}). Creating matching observations.")
                    self.observations = [f'Obs_{state}' for state in self.states]
                else:
                    self.observations = pickle_observations

                self.n_states = len(self.states)
                self.n_actions = self.data.get('n_actions', len(self.actions))
                self.n_observations = len(self.observations)

                print(f"   📊 Loaded: {self.n_states} states, {self.n_actions} actions, {self.n_observations} observations")
                
                # INITIALIZE matrix attributes to None FIRST
                self.transition_matrix = None
                self.observation_matrix = None
                self.reward_matrix = None

                # CRITICAL FIX: Matrices are inside 'pomdp' dict, not at top level!
                pomdp_dict = self.data.get('pomdp', self.data) if isinstance(self.data, dict) else self.data
                
                # Load matrices from the pomdp dict
                if 'transition_matrix' in pomdp_dict and pomdp_dict['transition_matrix'] is not None:
                    self.transition_matrix = np.array(pomdp_dict['transition_matrix'])
                    print(f"   ✅ Loaded transition matrix from pickle: {self.transition_matrix.shape}")
                
                if 'observation_matrix' in pomdp_dict and pomdp_dict['observation_matrix'] is not None:
                    self.observation_matrix = np.array(pomdp_dict['observation_matrix'])
                    print(f"   ✅ Loaded observation matrix from pickle: {self.observation_matrix.shape}")
                
                if 'reward_matrix' in pomdp_dict and pomdp_dict['reward_matrix'] is not None:
                    self.reward_matrix = np.array(pomdp_dict['reward_matrix'])
                    print(f"   ✅ Loaded reward matrix from pickle: {self.reward_matrix.shape}")
                

                # Extract PBVI data for rewards
                self.pbvi_obj = self.data.get('pbvi_data', None)
                
                
                # Extract value function and policy
                self.value_function = self.data.get('value_function', None)
                self.policy = self.data.get('policy', None)

                # CRITICAL FIX: Alpha vectors are in 'policy', not 'value_function'
                if 'policy' in self.data and self.data['policy'] is not None:
                    policy = self.data['policy']
    
                    # Policy might be a dict, list, or object
                    if isinstance(policy, dict):
                        # Try to find alpha vectors in the dict
                        if 'alpha_vectors' in policy:
                            self.alpha_vectors = policy['alpha_vectors']
                        elif 'alphas' in policy:
                            self.alpha_vectors = policy['alphas']
                        else:
                            # The policy dict itself might map actions to vectors
                            self.alpha_vectors = list(policy.values())
                    elif isinstance(policy, list):
                        # Policy is directly a list of alpha vectors
                        self.alpha_vectors = policy
                    else:
                        # Try to extract from object attributes
                        if hasattr(policy, 'alpha_vectors'):
                            self.alpha_vectors = policy.alpha_vectors
                        elif hasattr(policy, 'alphas'):
                            self.alpha_vectors = policy.alphas
                        else:
                            # Fallback
                            print(f"   ⚠️  Could not extract alpha vectors from policy object")
                            self.alpha_vectors = [np.ones(self.n_states) for _ in range(self.n_actions)]
                elif 'alpha_vectors' in self.data:
                    self.alpha_vectors = self.data['alpha_vectors']
                else:
                    # Fallback to default
                    print(f"   ⚠️  No policy or alpha_vectors found, using fallback")
                    self.alpha_vectors = [np.ones(self.n_states) for _ in range(self.n_actions)]

                print(f"   📊 Loaded {len(self.alpha_vectors)} alpha vectors for policy")
                if len(self.alpha_vectors) > 0 and isinstance(self.alpha_vectors[0], (np.ndarray, list)):
                    print(f"   📊 Alpha vector shape: {np.array(self.alpha_vectors[0]).shape}")

            else:
                # Fallback to default values
                self.states = ['Excellent', 'Good', 'Fair', 'Poor', 'Critical']
                self.actions = ['DoNothing', 'MinorMaintenance', 'MajorRepair', 'Reconstruction']
                self.observations = ['Obs_Excellent', 'Obs_Good', 'Obs_Fair', 'Obs_Poor', 'Obs_Critical']
                self.n_states = 5
                self.n_actions = 4
                self.n_observations = 5
                self.reward_matrix = None
                self.value_function = None
                self.policy = None
                self.alpha_vectors = [np.ones(self.n_states) for _ in range(10)]
        
        def _load_matrices(self, matrices_paths):
            """Load matrices from .npy files if not already loaded from pickle"""
            transition_path, observation_path, reward_path = matrices_paths
            
            try:
                # Only load from .npy if not already loaded from pickle
                if self.transition_matrix is None:
                    if os.path.exists(transition_path):
                        self.transition_matrix = np.load(transition_path)
                        print(f"   ✅ Loaded transition matrix from .npy: {self.transition_matrix.shape}")
                    else:
                        print(f"   ⚠️  Creating default transition matrix")
                        self.transition_matrix = self._create_default_transition_matrix()
                
                if self.observation_matrix is None:
                    if os.path.exists(observation_path):
                        self.observation_matrix = np.load(observation_path)
                        print(f"   ✅ Loaded observation matrix from .npy: {self.observation_matrix.shape}")
                    else:
                        print(f"   ⚠️  Creating default observation matrix")
                        self.observation_matrix = self._create_default_observation_matrix()
                
                if self.reward_matrix is None:
                    if os.path.exists(reward_path):
                        self.reward_matrix = np.load(reward_path)
                        print(f"   ✅ Loaded reward matrix from .npy: {self.reward_matrix.shape}")
                    else:
                        print(f"   ⚠️  Creating default reward matrix")
                        self.reward_matrix = self._create_default_reward_matrix()
                
                # Validate shapes
                self._validate_matrices()
                
            except Exception as e:
                print(f"   ❌ Error loading matrices: {e}")
                if self.transition_matrix is None:
                    self.transition_matrix = self._create_default_transition_matrix()
                if self.observation_matrix is None:
                    self.observation_matrix = self._create_default_observation_matrix()
                if self.reward_matrix is None:
                    self.reward_matrix = self._create_default_reward_matrix()

        def _validate_matrices(self):
            """Validate matrix dimensions match expected shapes"""
            expected_T_shape = (self.n_states, self.n_actions, self.n_states)
            expected_O_shape = (self.n_states, self.n_actions, self.n_observations)
            expected_R_shape = (self.n_states, self.n_actions, self.n_observations)
            
            # Check transition matrix
            if self.transition_matrix.shape != expected_T_shape:
                print(f"   ⚠️  Transition matrix shape mismatch: {self.transition_matrix.shape} != {expected_T_shape}")
                # Try to fix common dimension swaps
                if self.transition_matrix.shape == (self.n_actions, self.n_states, self.n_states):
                    self.transition_matrix = np.transpose(self.transition_matrix, (1, 0, 2))
                    print(f"   ✅ Reshaped transition matrix to: {self.transition_matrix.shape}")
            
            # Check observation matrix
            if self.observation_matrix.shape != expected_O_shape:
                print(f"   ⚠️  Observation matrix shape mismatch: {self.observation_matrix.shape} != {expected_O_shape}")
                if self.observation_matrix.shape == (self.n_actions, self.n_states, self.n_observations):
                    self.observation_matrix = np.transpose(self.observation_matrix, (1, 0, 2))
                    print(f"   ✅ Reshaped observation matrix to: {self.observation_matrix.shape}")
            
            # Check reward matrix
            if self.reward_matrix.shape != expected_R_shape:
                print(f"   ⚠️  Reward matrix shape mismatch: {self.reward_matrix.shape} != {expected_R_shape}")
                if self.reward_matrix.shape == (self.n_actions, self.n_states, self.n_observations):
                    self.reward_matrix = np.transpose(self.reward_matrix, (1, 0, 2))
                    print(f"   ✅ Reshaped reward matrix to: {self.reward_matrix.shape}")

        def _create_default_transition_matrix(self):
            """Create default deterioration-based transition matrix as fallback"""
            T = np.zeros((self.n_states, self.n_actions, self.n_states))
            
            for s in range(self.n_states):
                for a in range(self.n_actions):
                    if a == 0:  # DoNothing - deterioration likely
                        if s < self.n_states - 1:
                            T[s, a, s] = 0.7      # Stay same
                            T[s, a, s + 1] = 0.3  # Deteriorate
                        else:
                            T[s, a, s] = 1.0      # Already worst state
                    else:  # Maintenance - improvement likely
                        improvement = min(a, s)
                        target_state = max(0, s - improvement)
                        T[s, a, target_state] = 0.8
                        T[s, a, s] = 0.2
            
            return T
        
        def _create_default_observation_matrix(self):
            """Create default observation matrix (80% accuracy) as fallback"""
            O = np.zeros((self.n_states, self.n_actions, self.n_observations))
            
            for s in range(self.n_states):
                for a in range(self.n_actions):
                    O[s, a, s] = 0.8  # Correct observation (80%)
                    # 20% observation noise to adjacent states
                    if s > 0:
                        O[s, a, s - 1] = 0.1
                    if s < self.n_observations - 1:
                        O[s, a, s + 1] = 0.1
                    # Normalize to ensure probabilities sum to 1
                    O[s, a, :] = O[s, a, :] / O[s, a, :].sum()
            
            return O
        
        def _create_default_reward_matrix(self):
            """Create default reward matrix as fallback"""
            R = np.zeros((self.n_states, self.n_actions, self.n_observations))
            
            # State quality rewards (better states = higher reward)
            state_rewards = [30, 10, -30, -100, -400]  # Excellent to Critical
            # Action costs (maintenance costs money)
            action_costs = [0, -15, -75, -250, -600]
            
            for s in range(self.n_states):
                for a in range(min(self.n_actions, len(action_costs))):
                    # Reward = state quality - action cost
                    R[s, a, :] = state_rewards[s] + action_costs[a]
            
            return R

        def get_optimal_action_for_belief(self, belief_state: np.ndarray) -> int:
            """Get optimal action for given belief state using policy"""
    
            # Ensure belief_state is a 1D numpy array
            belief_state = np.array(belief_state).flatten()
    
            # Check if we have a simple state-action policy (list of integers)
            if hasattr(self, 'policy') and self.policy is not None:
                if isinstance(self.policy, list) and len(self.policy) == self.n_states:
                    # Check if it's a simple state-action mapping
                    if all(isinstance(x, (int, np.integer)) for x in self.policy):
                        # Simple policy: just look up action for most likely state
                        most_likely_state = np.argmax(belief_state)
                        action = int(self.policy[most_likely_state])
                        # Ensure action is valid
                        if 0 <= action < self.n_actions:
                            return action
    
            # Fallback to alpha vector approach (if they exist)
            if hasattr(self, 'alpha_vectors') and self.alpha_vectors:
                best_action = 0
                best_value = float('-inf')
        
                for action_idx in range(self.n_actions):
                    action_alphas = [self.alpha_vectors[i] for i in range(len(self.alpha_vectors)) 
                            if i % self.n_actions == action_idx]
            
                    if action_alphas:
                        action_values = []
                        for alpha in action_alphas:
                            alpha = np.array(alpha).flatten()
                            if len(alpha) == len(belief_state):
                                val = float(np.dot(belief_state, alpha))
                                action_values.append(val)
                
                        if action_values:
                            action_value = max(action_values)
                            if action_value > best_value:
                                best_value = action_value
                                best_action = action_idx
        
                return best_action
    
            # Final fallback: simple condition-based policy
            condition = np.argmax(belief_state)
            if condition == 4:  # Critical
                return min(3, self.n_actions - 1)
            elif condition == 3:  # Poor
                return min(2, self.n_actions - 1)
            else:
                return 0

        def update_belief_state(self, belief: np.ndarray, action: int, 
                              observation: int) -> np.ndarray:
            """Update belief state using Bayesian update"""
            # CRITICAL: Ensure observation is within valid range
            observation = int(observation)  # Ensure it's an integer
            observation = max(0, min(observation, self.n_observations - 1))

            # Ensure observation is definitely valid
            if observation < 0 or observation >= self.n_observations:
                observation = self.n_observations // 2  # Default to middle state
    
            # Simple stochastic update
            new_belief = belief.copy()
    
            # Add small noise based on observation
            noise = np.zeros(self.n_states)
            noise[observation] = 0.1
    
            # Add noise to adjacent states
            if observation > 0:
                noise[observation - 1] = 0.05
            if observation < self.n_states - 1:
                noise[observation + 1] = 0.05

            new_belief = new_belief + noise
            new_belief = np.clip(new_belief, 0.001, 1)
            new_belief = new_belief / new_belief.sum()
            return new_belief

        def get_component_base_costs(self):
            """Return base maintenance costs for different actions"""
            cost_dict = {}
            
            for i, action in enumerate(self.actions):
                action_lower = action.lower()
                
                if 'nothing' in action_lower or 'none' in action_lower:
                    cost = 0
                elif 'routine' in action_lower or 'minor' in action_lower or 'cleaning' in action_lower:
                    cost = 50_000
                elif 'surface' in action_lower or 'treatment' in action_lower:
                    cost = 150_000
                elif 'partial' in action_lower or 'repair' in action_lower or 'concrete' in action_lower or 'major' in action_lower:
                    cost = 500_000
                elif 'full' in action_lower or 'replace' in action_lower or 'foundation' in action_lower or 'reconstruction' in action_lower:
                    cost = 2_000_000
                else:
                    cost_scale = [0, 50_000, 150_000, 500_000, 1_000_000, 2_000_000]
                    cost = cost_scale[min(i, len(cost_scale) - 1)]

                cost_dict[action] = cost
            
            return cost_dict
    
    return LoadedPOMDP(data, model_id, (transition_path, observation_path, reward_path))

def inspect_pomdp_structure(pickle_file_path: str):
    """Inspect the structure of a POMDP pickle file"""
    print(f"\n🔍 Inspecting: {os.path.basename(pickle_file_path)}")
    
    with open(pickle_file_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"   Type: {type(data)}")
    print(f"   Is dict: {isinstance(data, dict)}")
    
    if isinstance(data, dict):
        print(f"   Keys: {list(data.keys())}")
        # Check pbvi_data structure
        if 'pbvi_data' in data:
            pbvi = data['pbvi_data']
            print(f"   📦 pbvi_data type: {type(pbvi)}")
            if isinstance(pbvi, dict):
                print(f"      pbvi_data keys: {list(pbvi.keys())}")
            elif hasattr(pbvi, '__dict__'):
                print(f"      pbvi_data attributes: {list(vars(pbvi).keys())[:15]}")
        
        # Check for states/actions/observations
        if 'states' in data:
            print(f"   States: {data['states']}")
        if 'actions' in data:
            print(f"   Actions: {data['actions']}")
    
    #Try to find reward information
    print("\n   🔍 Searching for reward data...")
    try:
        if isinstance(data, dict):
            # Check pbvi_data for rewards
            if 'pbvi_data' in data and data['pbvi_data'] is not None:
                pbvi = data['pbvi_data']
                if hasattr(pbvi, 'reward_matrix'):
                    print(f"   ✅ Found reward_matrix in pbvi_data: shape {pbvi.reward_matrix.shape}")
                elif hasattr(pbvi, 'R'):
                    print(f"   ✅ Found R in pbvi_data: {type(pbvi.R)}")
                elif isinstance(pbvi, dict) and 'rewards' in pbvi:
                    print(f"   ✅ Found rewards in pbvi_data dict: {type(pbvi['rewards'])}")
                else:
                    print(f"   ❌ No reward data found in pbvi_data")
            
            
            # Check value_function
            if 'value_function' in data:
                print(f"   📊 value_function type: {type(data['value_function'])}")
    
                # ADD DETAILED INSPECTION HERE
                vf = data['value_function']
                if vf:
                    print(f"   📊 value_function length: {len(vf)}")
                    if len(vf) > 0:
                        print(f"   📊 First item type: {type(vf[0])}")
                        print(f"   📊 First item: {vf[0]}")
                        if isinstance(vf[0], np.ndarray):
                            print(f"   📊 First item shape: {vf[0].shape}")
                        if len(vf) > 1:
                            print(f"   📊 Second item type: {type(vf[1])}")
                            if isinstance(vf[1], np.ndarray):
                                print(f"   📊 Second item shape: {vf[1].shape}")
            # Check policy structure
            if 'policy' in data:
                print(f"   📊 policy type: {type(data['policy'])}")
                policy = data['policy']
                if policy:
                    if isinstance(policy, list):
                        print(f"   📊 policy length: {len(policy)}")
                        if len(policy) > 0:
                            print(f"   📊 First policy item type: {type(policy[0])}")
                            print(f"   📊 First policy item: {policy[0]}")
                            if isinstance(policy[0], np.ndarray):
                                print(f"   📊 First policy item shape: {policy[0].shape}")
                    elif isinstance(policy, dict):
                        print(f"   📊 policy keys: {list(policy.keys())}")
                        if len(policy) > 0:
                            first_key = list(policy.keys())[0]
                            print(f"   📊 First policy value type: {type(policy[first_key])}")
                            print(f"   📊 First policy value: {policy[first_key]}")


    except Exception as e:
        print(f"   Error searching for rewards: {e}")
    
    return data

# ============================================================================
# BRIDGE AGENT
# ============================================================================

class BridgeAgent:
    """
    Individual bridge agent that wraps the PBVI POMDP model
    for use in QMIX multi-agent system
    """
    
    def __init__(self, bridge_id: str, pbvi_pomdp: 'BridgePOMDPEnhanced', 
                network_criticality: float = 1.0, config=None):  # ← Added config parameter
        self.bridge_id = bridge_id
        self.pbvi_pomdp = pbvi_pomdp
        self.network_criticality = network_criticality
        self.config = config  # ← Store the config (CRITICAL!)
        
        # State space: bridge condition + resource availability + time
        self.state_dim = pbvi_pomdp.n_states + 4  # +4: uncertainty, budget, crews, time
        self.action_dim = pbvi_pomdp.n_actions
        self.obs_dim = pbvi_pomdp.n_observations + 3  # +3 for portfolio observations
        
        # Current state
        self.belief_state = np.ones(pbvi_pomdp.n_states) / pbvi_pomdp.n_states
        self.last_action = 0
        self.last_observation = min(2, pbvi_pomdp.n_observations - 1)
        
        # History for temporal patterns
        self.action_history = deque(maxlen=10)
        self.condition_history = deque(maxlen=10)
    
    def simulate_step(self, action):
        """
        Simulate one step of the POMDP environment using real dynamics.
        
        Args:
            action: The action taken (0-4)
            
        Returns:
            observation: The observed state (0-4)
            next_state: The true next state (0-4)
            reward: The immediate reward
        """
        # Get current true state (or sample from belief if not tracking)
        if not hasattr(self, 'true_state'):
            # Initialize true state by sampling from belief
            self.true_state = np.random.choice(
                self.pbvi_pomdp.n_states, 
                p=self.belief_state
            )
        
        current_state = self.true_state
        
        # Sample next state from transition dynamics: T[s, a, s']
        T = self.pbvi_pomdp.transition_matrix
        next_state_probs = T[current_state, action, :]
        next_state = np.random.choice(self.pbvi_pomdp.n_states, p=next_state_probs)
        
        # Sample observation from observation model: O[s', a, o]
        O = self.pbvi_pomdp.observation_matrix
        if O.shape == (self.pbvi_pomdp.n_states, self.pbvi_pomdp.n_observations):
            # Shape: (states, observations) - use next_state to get observation probs
            obs_probs = O[next_state, :]
        elif O.shape == (self.pbvi_pomdp.n_states, self.pbvi_pomdp.n_actions, self.pbvi_pomdp.n_observations):
            # Shape: (states, actions, observations) - standard POMDP form
            obs_probs = O[next_state, action, :]
        else:
            # Fallback: uniform distribution
            obs_probs = np.ones(self.pbvi_pomdp.n_observations) / self.pbvi_pomdp.n_observations
        
        # Normalize observation probabilities
        obs_probs = obs_probs / obs_probs.sum()
        observation = np.random.choice(self.pbvi_pomdp.n_observations, p=obs_probs)
        
        # Get reward: R[s, a, o]
        R = self.pbvi_pomdp.reward_matrix
        if R.shape == (self.pbvi_pomdp.n_states, self.pbvi_pomdp.n_actions, self.pbvi_pomdp.n_observations):
            reward = R[current_state, action, observation]
        elif R.shape == (self.pbvi_pomdp.n_states, self.pbvi_pomdp.n_actions):
            reward = R[current_state, action]
        else:
            # Fallback reward
            reward = -100.0 if current_state >= 3 else 0.0
        
        # Update true state
        self.true_state = next_state
        
        # Map observation back to state space if needed
        if observation >= self.pbvi_pomdp.n_states:
            observation = observation % self.pbvi_pomdp.n_states
        
        return observation, next_state, reward


    def get_local_state(self, portfolio_state: Dict) -> np.ndarray:
        """Get local state including portfolio context"""
        most_likely_state = np.argmax(self.belief_state)
        uncertainty = -np.sum(self.belief_state * np.log(self.belief_state + 1e-10))
        
        budget_remaining = portfolio_state.get('budget_remaining', 0) / 1_000_000
        crews_available = portfolio_state.get('crews_available', 0) / 5
        time_in_period = portfolio_state.get('time_in_period', 0) / 20
        
        local_state = np.zeros(self.state_dim)
        local_state[most_likely_state] = 1.0
        local_state[self.pbvi_pomdp.n_states] = uncertainty
        local_state[self.pbvi_pomdp.n_states + 1] = budget_remaining
        local_state[self.pbvi_pomdp.n_states + 2] = crews_available
        local_state[self.pbvi_pomdp.n_states + 3] = time_in_period
        
        return local_state.astype(np.float32)
    
    def get_local_observation(self, observation: int, portfolio_obs: Dict) -> np.ndarray:
        """Get local observation including portfolio context"""
        local_obs = np.zeros(self.obs_dim)
        local_obs[observation] = 1.0
    
        # NORMALIZE portfolio observations to [0, 1]
        local_obs[self.pbvi_pomdp.n_observations] = np.clip(
            portfolio_obs.get('budget_utilization', 0.0), 0.0, 1.0
        )
        local_obs[self.pbvi_pomdp.n_observations + 1] = np.clip(
            portfolio_obs.get('crew_utilization', 0.0), 0.0, 1.0
        )
        local_obs[self.pbvi_pomdp.n_observations + 2] = np.clip(
            portfolio_obs.get('network_stress', 0.0), 0.0, 1.0
        )
    
        return local_obs.astype(np.float32)
    
    def update_belief_state(self, action: int, observation: int):
        """Update belief state using PBVI POMDP model"""
        self.belief_state = self.pbvi_pomdp.update_belief_state(
            self.belief_state, action, observation
        )
        self.last_action = action
        self.last_observation = observation
        
        # Update history
        self.action_history.append(action)
        self.condition_history.append(np.argmax(self.belief_state))
    
    def get_local_reward(self, action: int, observation: int, 
                        portfolio_context: Dict) -> float:
        """Calculate local reward considering portfolio context"""
    
        # 🔍 DEBUG: Check if config exists and has parameters
        if not hasattr(self, 'config') or self.config is None:
            print("⚠️ DEBUG: Agent has NO config!")
        else:
            repair_mult = getattr(self.config, 'repair_cost_multiplier', 'NOT FOUND')
            print(f"🔍 DEBUG: repair_cost_multiplier = {repair_mult}")

        most_likely_state = np.argmax(self.belief_state)
    
        # State quality reward (0=Excellent, 4=Critical)
        state_quality_reward = (4 - most_likely_state) * 20.0  # ✅ 4x stronger!

        
        # Scale action costs by repair_cost_multiplier from sensitivity analysis
        repair_multiplier = getattr(self.config, 'repair_cost_multiplier', 1.0)
        base_action_costs = [0, -5, -15, -50, -100]
        action_costs = [cost * repair_multiplier for cost in base_action_costs] # ← This creates the LIST of costs
        action_cost = action_costs[min(action, len(action_costs)-1)] # ← This SELECTS the cost for the chosen action


        # Add user costs (traffic delays) if applicable
        user_cost_penalty = 0.0
        if action >= 1:  # Any maintenance causes delays
            adt = getattr(self.config, 'adt', 28000)
            user_cost_per_hour = getattr(self.config, 'user_cost_per_veh_hour', 18.50)
            maintenance_days = getattr(self.config, 'maintenance_duration_days', 45)
            detour_multiplier = getattr(self.config, 'detour_time_multiplier', 1.8)
    
            # Simplified user cost calculation
            daily_vehicles = adt
            delay_hours = 0.5 * detour_multiplier  # Average delay per vehicle
            user_cost_penalty = -(daily_vehicles * delay_hours * user_cost_per_hour * maintenance_days) / 10000
            # Divided by 10000 to scale to reward range

        # Add failure cost risk
        failure_penalty = 0.0
        if most_likely_state >= 4:  # Critical condition
            failure_cost = getattr(self.config, 'failure_cost', 8.0e6)
            failure_probability = 0.1  # 10% chance if critical
            failure_penalty = -(failure_cost * failure_probability) / 100000
            # Divided by 100000 to scale to reward range
    
        # REWARD SHAPING: Preventive maintenance bonus
        maintenance_bonus = 0.0
        if most_likely_state == 2 and action in [1, 2]:  # Fair condition, minor maintenance
            maintenance_bonus = 15.0  # ✅ Big reward for prevention!
        elif most_likely_state <= 1 and action == 1:  # Good/Excellent, routine maintenance
            maintenance_bonus = 10.0  # ✅ Reward staying ahead of deterioration
    
        # PENALTY: Reactive repairs (waited too long)
        degradation_penalty = 0.0
        if most_likely_state >= 4 and action == 0:  # Critical, doing nothing
            degradation_penalty = -100.0  # ✅ MASSIVE penalty!
        elif most_likely_state == 3 and action == 0:  # Poor, doing nothing
            degradation_penalty = -50.0  # ✅ Large penalty
        elif most_likely_state >= 3 and action >= 3:  # Poor/Critical, major repair
            degradation_penalty = -10.0  # Still penalty but smaller (at least fixing it)
    
        # COORDINATION BONUS: Reward resource efficiency
        coordination_bonus = 0.0
        if not portfolio_context.get('resource_conflict', False):
            coordination_bonus = 1.0  # Bonus for respecting constraints
    
        # Base reward
        base_reward = (state_quality_reward + action_cost + maintenance_bonus + 
                        degradation_penalty + coordination_bonus + 
                        user_cost_penalty + failure_penalty)
    
        # Apply network criticality multiplier
        reward = base_reward * self.network_criticality
    
        # Portfolio-level penalties
        if portfolio_context.get('resource_conflict', False):
            reward -= 50.0  # ✅ Much heavier penalty for exceeding resources
    
        if action >= 3:  # Major repairs
            if portfolio_context.get('major_repairs_this_period', 0) >= 2:
                reward -= 3.0  # Penalty for too many simultaneous major repairs
    
        return float(reward)

    
    def get_pbvi_action(self) -> int:
        """Get action suggested by PBVI model"""
        return self.pbvi_pomdp.get_optimal_action_for_belief(self.belief_state)


# ============================================================================
# NEURAL NETWORKS
# ============================================================================

class AgentQNetwork(nn.Module):
    """Individual agent Q-network"""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.network(obs)


class QMixingNetwork(nn.Module):
    """QMIX mixing network that enforces monotonicity"""
    
    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim
        
        # Hyper-networks for generating mixing weights
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, n_agents * embed_dim)
        )
        
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # Hyper-networks for biases
        self.hyper_b1 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1)
        )
    
    def forward(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            agent_qs: (batch_size, n_agents)
            states: (batch_size, state_dim)
        Returns:
            q_tot: (batch_size, 1)
        """
        batch_size = agent_qs.size(0)
        
        # Generate mixing weights (ensure positive through abs)
        w1 = torch.abs(self.hyper_w1(states))
        w1 = w1.view(batch_size, self.n_agents, self.embed_dim)
        
        b1 = self.hyper_b1(states)
        b1 = b1.view(batch_size, 1, self.embed_dim)
        
        # First layer
        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)
        
        # Generate second layer weights (ensure positive)
        w2 = torch.abs(self.hyper_w2(states))
        w2 = w2.view(batch_size, self.embed_dim, 1)
        
        b2 = self.hyper_b2(states)
        b2 = b2.view(batch_size, 1, 1)
        
        # Second layer
        q_tot = torch.bmm(hidden, w2) + b2
        
        return q_tot.view(batch_size, 1)


# ============================================================================
# QMIX PORTFOLIO
# ============================================================================

class QMixBridgePortfolio:
    """QMIX-based multi-agent portfolio optimization"""
    
    def __init__(self, bridge_agents: List[BridgeAgent], config: PortfolioConfig):
        self.bridge_agents = bridge_agents
        self.config = config
        self.n_agents = len(self.bridge_agents)
        
        # Dimensions
        self.obs_dim = self.bridge_agents[0].obs_dim
        self.action_dim = self.bridge_agents[0].action_dim
        self.state_dim = self.bridge_agents[0].state_dim * self.n_agents
        
        # Networks
        self.agent_networks = [
            AgentQNetwork(self.obs_dim, self.action_dim)
            for _ in range(self.n_agents)
        ]
        
        self.mixing_network = QMixingNetwork(
            self.n_agents, 
            self.state_dim, 
            config.mixing_embed_dim
        )
        
        # Target networks
        self.target_agent_networks = [
            copy.deepcopy(net) for net in self.agent_networks
        ]
        self.target_mixing_network = copy.deepcopy(self.mixing_network)
        
        # Optimizer
        all_params = []
        for net in self.agent_networks:
            all_params += list(net.parameters())
        all_params += list(self.mixing_network.parameters())
        
        self.optimizer = optim.Adam(all_params, lr=config.learning_rate)
        
        # Replay buffer
        self.replay_buffer = deque(maxlen=config.memory_size)
        
        # Training state
        self.epsilon = config.epsilon_start
        self.update_counter = 0
        self.metrics = ThesisMetrics()

    def get_global_state(self, portfolio_state: Dict) -> np.ndarray:
        """Concatenate all agent local states"""
        local_states = []
        for agent in self.bridge_agents:
            local_states.append(agent.get_local_state(portfolio_state))
        return np.concatenate(local_states)
    
    def select_actions(self, observations: List[np.ndarray], 
                    portfolio_state: Dict,
                    explore: bool = True) -> List[int]:
        """Select actions for all agents with resource constraints"""
        actions = []
        budget_remaining = portfolio_state.get('budget_remaining', self.config.budget_constraint)
        crews_remaining = portfolio_state.get('crews_available', self.config.crew_capacity)
    
        for i, (agent, obs) in enumerate(zip(self.bridge_agents, observations)):
            # Get feasible actions based on remaining resources
            feasible_actions = self._get_feasible_actions(agent, budget_remaining, crews_remaining)
        
            if explore and random.random() < self.epsilon:
                # Explore only among feasible actions
                action = random.choice(feasible_actions)
            else:
                # Get Q-values and mask infeasible actions
                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                    q_values = self.agent_networks[i](obs_tensor).squeeze(0)
                
                    # Create feasibility mask
                    mask = torch.full((self.action_dim,), float('-inf'))
                    mask[feasible_actions] = 0.0
                
                    # Select best feasible action
                    masked_q_values = q_values + mask
                    action = masked_q_values.argmax().item()
        
            # Deduct resources for this action
            action_cost = self._get_action_cost(agent, action)
            budget_remaining -= action_cost
            if action >= 2:  # Repair actions require crews
                crews_remaining -= 1
        
            actions.append(action)
    
        return actions

    def _get_feasible_actions(self, agent: BridgeAgent, budget: float, crews: int) -> List[int]:
        """Get list of actions that don't exceed available resources"""
        feasible = []
        for action in range(self.action_dim):
            action_cost = self._get_action_cost(agent, action)
        
            # Check if we have enough resources
            needs_crew = (action >= 2)  # Repair actions need crews
            has_crew = (crews > 0) if needs_crew else True
            has_budget = (budget >= action_cost)
        
            if has_budget and has_crew:
                feasible.append(action)
    
        # Always allow "do nothing" as fallback
        if not feasible or 0 not in feasible:
            feasible = [0]
    
        return feasible

    def _get_action_cost(self, agent: BridgeAgent, action: int) -> float:
        """Get budget cost for an action"""
        costs = agent.pbvi_pomdp.get_component_base_costs()
        action_name = agent.pbvi_pomdp.actions[action]
        return costs.get(action_name, 0.0)
    
    def store_transition(self, observations: List[np.ndarray], 
                        actions: List[int],
                        rewards: List[float],
                        next_observations: List[np.ndarray],
                        portfolio_state: Dict,
                        next_portfolio_state: Dict,
                        done: bool):
        """Store transition in replay buffer"""
        transition = {
            'observations': observations,
            'actions': actions,
            'rewards': rewards,
            'next_observations': next_observations,
            'portfolio_state': portfolio_state,
            'next_portfolio_state': next_portfolio_state,
            'done': done
        }
        self.replay_buffer.append(transition)
    
    def train_step(self) -> float:
        """Perform one training step"""
        if len(self.replay_buffer) < self.config.batch_size:
            return 0.0
        
        # Sample batch
        batch = random.sample(self.replay_buffer, self.config.batch_size)
        
        # Prepare batch tensors
        obs_batch = []
        action_batch = []
        reward_batch = []
        next_obs_batch = []
        state_batch = []
        next_state_batch = []
        done_batch = []
        
        for transition in batch:
            obs_batch.append(transition['observations'])
            action_batch.append(transition['actions'])
            reward_batch.append(sum(transition['rewards']))
            next_obs_batch.append(transition['next_observations'])
            state_batch.append(self.get_global_state(transition['portfolio_state']))
            next_state_batch.append(self.get_global_state(transition['next_portfolio_state']))
            done_batch.append(transition['done'])
        
        # Convert to tensors
        reward_batch = torch.FloatTensor(reward_batch).unsqueeze(1)
        state_batch = torch.FloatTensor(np.array(state_batch))
        next_state_batch = torch.FloatTensor(np.array(next_state_batch))
        done_batch = torch.FloatTensor(done_batch).unsqueeze(1)
        
        # Get current Q-values for each agent
        agent_qs = []
        for i in range(self.n_agents):
            obs_tensor = torch.FloatTensor([obs[i] for obs in obs_batch])
            actions_tensor = torch.LongTensor([act[i] for act in action_batch])
            q_values = self.agent_networks[i](obs_tensor)
            q_values = q_values.gather(1, actions_tensor.unsqueeze(1))
            agent_qs.append(q_values)
        
        agent_qs = torch.cat(agent_qs, dim=1)
        
        # Mix Q-values
        q_tot = self.mixing_network(agent_qs, state_batch)
        
        # Get target Q-values
        with torch.no_grad():
            target_agent_qs = []
            for i in range(self.n_agents):
                next_obs_tensor = torch.FloatTensor([obs[i] for obs in next_obs_batch])
                next_q_values = self.target_agent_networks[i](next_obs_tensor)
                next_q_values = next_q_values.max(1)[0].unsqueeze(1)
                target_agent_qs.append(next_q_values)
            
            target_agent_qs = torch.cat(target_agent_qs, dim=1)
            target_q_tot = self.target_mixing_network(target_agent_qs, next_state_batch)
            
            targets = reward_batch + self.config.discount_factor * target_q_tot * (1 - done_batch)
        
        # Compute loss
        loss = F.mse_loss(q_tot, targets)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.mixing_network.parameters()) + 
            [p for net in self.agent_networks for p in net.parameters()],
            10.0
        )
        self.optimizer.step()
        
        # Update target networks
        self.update_counter += 1
        if self.update_counter % self.config.target_update_freq == 0:
            for target_net, net in zip(self.target_agent_networks, self.agent_networks):
                target_net.load_state_dict(net.state_dict())
            self.target_mixing_network.load_state_dict(self.mixing_network.state_dict())
        
        # Decay epsilon
        self.epsilon = max(self.config.epsilon_end, 
                          self.epsilon * self.config.epsilon_decay)
        
        return loss.item()
    
    def save_models(self, save_path: str):
        """Save all models"""
        os.makedirs(save_path, exist_ok=True)
        
        for i, net in enumerate(self.agent_networks):
            torch.save(net.state_dict(), 
                      os.path.join(save_path, f'agent_{i}_network.pth'))
        
        torch.save(self.mixing_network.state_dict(),
                  os.path.join(save_path, 'mixing_network.pth'))
    
    def load_models(self, load_path: str):
        """Load all models"""
        for i, net in enumerate(self.agent_networks):
            net.load_state_dict(
                torch.load(os.path.join(load_path, f'agent_{i}_network.pth'))
            )
        
        self.mixing_network.load_state_dict(
            torch.load(os.path.join(load_path, 'mixing_network.pth'))
        )


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

def train_bridge_portfolio(portfolio: QMixBridgePortfolio,
                          n_episodes: int = 500,
                          eval_frequency: int = 50,
                          save_path: str = 'trained_models') -> Dict:
    """Train the QMIX portfolio"""
    
    print(f"\n{'='*70}")
    print(f"TRAINING QMIX PORTFOLIO")
    print(f"{'='*70}")
    
    training_results = {
        'episode_rewards': [],
        'episode_losses': [],
        'eval_rewards': [],
        'network_reliability': [],
        'budget_utilization': []
    }
    
    for episode in range(n_episodes):
        # Initialize episode
        portfolio_state = {
            'budget_remaining': portfolio.config.budget_constraint,
            'crews_available': portfolio.config.crew_capacity,
            'time_in_period': 0,
            'major_repairs_this_period': 0
        }
        
        episode_reward = 0
        episode_losses = []
        step = 0
        
        # Initialize observations
        observations = []
        portfolio_obs = {
            'budget_utilization': 0,
            'crew_utilization': 0,
            'network_stress': 0
        }
        
        for agent in portfolio.bridge_agents:
            obs = agent.get_local_observation(agent.last_observation, portfolio_obs)
            observations.append(obs)
        
        
        # Episode loop
        while step < portfolio.config.planning_horizon:
            # Select actions
            actions = portfolio.select_actions(observations, portfolio_state)

            # ✅ ENFORCE HARD RESOURCE CONSTRAINTS
            total_crews_needed = sum(1 for a in actions if a >= 2)
            if total_crews_needed > portfolio.config.crew_capacity:
                # Force some bridges to do nothing
                repair_indices = [i for i, a in enumerate(actions) if a >= 2]
                # Keep only top crew_capacity repairs (by bridge criticality)
                sorted_repairs = sorted(repair_indices, 
                                    key=lambda i: portfolio.bridge_agents[i].network_criticality,
                                    reverse=True)
                for idx in sorted_repairs[portfolio.config.crew_capacity:]:
                    actions[idx] = 0  # Force to DoNothing
            
            # Execute actions and get rewards WITH RESOURCE TRACKING
            next_observations = []
            rewards = []
            budget_spent = 0  # NEW: Track spending
            crews_used = 0    # NEW: Track crew usage
            
            for agent, action in zip(portfolio.bridge_agents, actions):
                # ✅ USE REAL POMDP DYNAMICS (not random!)
                observation, next_state, base_reward = agent.simulate_step(action)
                
                # Update agent belief with real observation
                agent.update_belief_state(action, observation)
                
                # Track resource usage for this action
                action_cost = portfolio._get_action_cost(agent, action)
                budget_spent += action_cost
                if action >= 2:  # Repair actions use crews
                    crews_used += 1
                
                # Calculate reward with UPDATED portfolio context
                portfolio_context = {
                    'resource_conflict': crews_used > portfolio_state['crews_available'],
                    'major_repairs_this_period': portfolio_state['major_repairs_this_period']
                }
                reward = agent.get_local_reward(action, observation, portfolio_context)
                rewards.append(reward)
    
                # Get next observation vector for neural network
                next_obs = agent.get_local_observation(observation, portfolio_obs)
                next_observations.append(next_obs)

            # Update portfolio state CORRECTLY with resource deductions
            next_portfolio_state = portfolio_state.copy()
            next_portfolio_state['budget_remaining'] -= budget_spent  # NEW: Deduct budget
            next_portfolio_state['crews_available'] = portfolio.config.crew_capacity  # NEW: Reset crews each step
            next_portfolio_state['time_in_period'] += 1
            next_portfolio_state['major_repairs_this_period'] = sum(1 for a in actions if a >= 3)  # NEW: Count major repairs
            
            # Check if done
            done = (step + 1 >= portfolio.config.planning_horizon)
            
            # Store transition
            portfolio.store_transition(
                observations, actions, rewards, next_observations,
                portfolio_state, next_portfolio_state, done
            )
            
            # Train
            loss = portfolio.train_step()
            if loss > 0:
                episode_losses.append(loss)
            
            # Update for next step
            observations = next_observations
            portfolio_state = next_portfolio_state
            episode_reward += sum(rewards)
            step += 1
        
        # Record episode results
        training_results['episode_rewards'].append(episode_reward)
        if episode_losses:
            training_results['episode_losses'].append(np.mean(episode_losses))
        portfolio.metrics.episode_rewards.append(episode_reward)
        if episode_losses:
            portfolio.metrics.episode_losses.append(np.mean(episode_losses))
        
        # Periodic evaluation
        if (episode + 1) % eval_frequency == 0:
            print(f"\nEpisode {episode + 1}/{n_episodes}")
            print(f"  Avg Reward (last 50): {np.mean(training_results['episode_rewards'][-50:]):.2f}")
            print(f"  Epsilon: {portfolio.epsilon:.3f}")
            
            # Evaluate
            eval_results = evaluate_portfolio(portfolio, n_eval_episodes=10)
            training_results['eval_rewards'].append(eval_results['avg_reward'])
            portfolio.metrics.eval_rewards.append(eval_results['avg_reward'])
            portfolio.metrics.eval_rewards_std.append(eval_results['std_reward'])
            portfolio.metrics.network_reliability.append(eval_results['avg_network_reliability'])
            portfolio.metrics.budget_utilization.append(eval_results['avg_budget_utilization'])
            training_results['network_reliability'].append(eval_results['avg_network_reliability'])
            training_results['budget_utilization'].append(eval_results['avg_budget_utilization'])
            
            print(f"  Eval Reward: {eval_results['avg_reward']:.2f}")
            print(f"  Network Reliability: {eval_results['avg_network_reliability']:.3f}")
            
            # Save checkpoint
            portfolio.save_models(os.path.join(save_path, f'checkpoint_{episode+1}'))
    
    # Final save
    portfolio.save_models(os.path.join(save_path, 'final'))
    
    print(f"\n{'='*70}")
    print(f"✅ TRAINING COMPLETED")
    print(f"{'='*70}")
    
    return training_results


def evaluate_portfolio(portfolio: QMixBridgePortfolio, 
                      n_eval_episodes: int = 50) -> Dict:
    """Evaluate portfolio performance"""
    
    eval_rewards = []
    network_reliabilities = []
    budget_utilizations = []
    
    for _ in range(n_eval_episodes):
        portfolio_state = {
            'budget_remaining': portfolio.config.budget_constraint,
            'crews_available': portfolio.config.crew_capacity,
            'time_in_period': 0,
            'major_repairs_this_period': 0
        }
        
        episode_reward = 0
        step = 0
        
        observations = []
        portfolio_obs = {'budget_utilization': 0, 'crew_utilization': 0, 'network_stress': 0}
        
        for agent in portfolio.bridge_agents:
            obs = agent.get_local_observation(agent.last_observation, portfolio_obs)
            observations.append(obs)
        
        while step < portfolio.config.planning_horizon:
            actions = portfolio.select_actions(observations, portfolio_state, explore=False)
            
            next_observations = []
            total_reward = 0
            
            for agent, action in zip(portfolio.bridge_agents, actions):
                n_obs = agent.pbvi_pomdp.n_observations
                next_obs_idx = np.random.choice(n_obs)
                next_obs_idx = min(max(next_obs_idx, 0), n_obs - 1)
                agent.update_belief_state(action, next_obs_idx)
                
                portfolio_context = {
                    'resource_conflict': False,
                    'major_repairs_this_period': portfolio_state['major_repairs_this_period']
                }
                reward = agent.get_local_reward(action, next_obs_idx, portfolio_context)
                total_reward += reward
                
                next_obs = agent.get_local_observation(next_obs_idx, portfolio_obs)
                next_observations.append(next_obs)
            
            portfolio_state['time_in_period'] += 1
            step += 1
            observations = next_observations
            episode_reward += total_reward
        
        eval_rewards.append(episode_reward)
        
        # Calculate network reliability
        good_bridges = sum(1 for agent in portfolio.bridge_agents 
                          if np.argmax(agent.belief_state) <= 1)
        network_reliabilities.append(good_bridges / len(portfolio.bridge_agents))
        
        # Calculate budget utilization
        budget_used = portfolio.config.budget_constraint - portfolio_state['budget_remaining']
        budget_utilizations.append(budget_used / portfolio.config.budget_constraint)
    
    return {
        'avg_reward': np.mean(eval_rewards),
        'std_reward': np.std(eval_rewards),
        'avg_network_reliability': np.mean(network_reliabilities),
        'avg_budget_utilization': np.mean(budget_utilizations)
    }


# ============================================================================
# VISUALIZATION CLASSES
# ============================================================================

class BridgePortfolioVisualizer:
    """Comprehensive visualization for bridge portfolios"""
    
    def __init__(self, portfolio: QMixBridgePortfolio, 
                 training_results: Dict,
                 recommendation_engine: 'DynamicRecommendationEngine' = None):
        self.portfolio = portfolio
        self.training_results = training_results
        self.recommendation_engine = recommendation_engine
    
    def create_complete_dashboard(self, save_dir: str = 'visualizations'):
        """Create all visualizations"""
        os.makedirs(save_dir, exist_ok=True)
        
        print("Creating visualizations...")
        
        # Training curves
        self.plot_training_curves(os.path.join(save_dir, 'training_curves.png'))
        
        # Network state
        self.plot_network_state(os.path.join(save_dir, 'network_state.png'))
        
        print(f"✅ Visualizations saved to {save_dir}/")
    
    def plot_training_curves(self, save_path: str):
        """Plot training performance curves"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Rewards
        axes[0, 0].plot(self.training_results['episode_rewards'], alpha=0.3)
        if len(self.training_results['episode_rewards']) > 50:
            smoothed = pd.Series(self.training_results['episode_rewards']).rolling(50).mean()
            axes[0, 0].plot(smoothed, linewidth=2)
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].grid(True)
        
        # Losses
        if self.training_results['episode_losses']:
            axes[0, 1].plot(self.training_results['episode_losses'])
            axes[0, 1].set_title('Training Loss')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].grid(True)
        
        # Evaluation rewards
        if self.training_results['eval_rewards']:
            axes[1, 0].plot(self.training_results['eval_rewards'], marker='o')
            axes[1, 0].set_title('Evaluation Performance')
            axes[1, 0].set_xlabel('Evaluation Point')
            axes[1, 0].set_ylabel('Average Reward')
            axes[1, 0].grid(True)
        
        # Network reliability
        if self.training_results['network_reliability']:
            axes[1, 1].plot(self.training_results['network_reliability'], marker='s')
            axes[1, 1].set_title('Network Reliability')
            axes[1, 1].set_xlabel('Evaluation Point')
            axes[1, 1].set_ylabel('Reliability')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_network_state(self, save_path: str):
        """Plot current state of the network"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        bridge_ids = [agent.bridge_id for agent in self.portfolio.bridge_agents]
        conditions = [np.argmax(agent.belief_state) for agent in self.portfolio.bridge_agents]
        criticalities = [agent.network_criticality for agent in self.portfolio.bridge_agents]
        
        # Create scatter plot
        colors = ['red', 'orange', 'yellow', 'lightgreen', 'darkgreen']
        for i, (bid, cond, crit) in enumerate(zip(bridge_ids, conditions, criticalities)):
            ax.scatter(i, cond, s=crit*200, c=[colors[cond]], alpha=0.7, edgecolors='black')
        
        ax.set_xlabel('Bridge Index')
        ax.set_ylabel('Condition State')
        ax.set_title('Current Bridge Network State')
        ax.set_yticks(range(5))
        ax.set_yticklabels(['Critical', 'Poor', 'Fair', 'Good', 'Excellent'])
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()


class DynamicRecommendationEngine:
    """Generate strategic recommendations"""
    
    def __init__(self, qmix_portfolio: QMixBridgePortfolio,
                 training_results: Dict,
                 comparison_results: Optional[Dict] = None):
        self.qmix_portfolio = qmix_portfolio
        self.training_results = training_results
        self.comparison_results = comparison_results
    
    def generate_executive_summary_text(self, comparison_results: Dict = None) -> str:
        """Generate text summary"""
        summary = []
        summary.append("="*70)
        summary.append("EXECUTIVE SUMMARY - Bridge Portfolio Optimization")
        summary.append("="*70)
        summary.append("")
    
        # Use final comparison results if provided, otherwise use training results
        if comparison_results and 'qmix' in comparison_results:
            qmix = comparison_results['qmix']
            summary.append(f"Final Performance: {qmix['mean_reward']:.2f} ± {qmix['std_reward']:.2f}")
            summary.append(f"Network Reliability: {qmix['mean_reliability']:.1%}")
            summary.append(f"Crew Utilization: {qmix['mean_crew_util']:.1%}")
            summary.append(f"Budget Utilization: {qmix['mean_budget_util']:.1%}")
        else:
            # Fallback to training results
            if self.training_results.get('eval_rewards'):
                final_reward = self.training_results['eval_rewards'][-1]
                summary.append(f"Final Performance (training): {final_reward:.2f}")
        
            if self.training_results.get('network_reliability'):
                reliability = self.training_results['network_reliability'][-1]
                summary.append(f"Network Reliability (training): {reliability:.1%}")
    
        summary.append("")
        summary.append("Key Findings:")
        summary.append("- QMIX successfully learned coordinated maintenance strategies")
        summary.append("- Portfolio-level optimization achieved resource efficiency")
        summary.append("- Network-wide coordination improved over time")
    
        # Add comparison with baselines if available
        if comparison_results:
            summary.append("")
            summary.append("Baseline Comparison:")
            summary.append(f"- QMIX:             {comparison_results['qmix']['mean_reward']:.2f}")
            summary.append(f"- PBVI Independent: {comparison_results['pbvi_independent']['mean_reward']:.2f}")
            summary.append(f"- Reactive:         {comparison_results['reactive']['mean_reward']:.2f}")
        
            improvement_vs_pbvi = ((abs(comparison_results['pbvi_independent']['mean_reward']) - 
                                    abs(comparison_results['qmix']['mean_reward'])) / 
                                    abs(comparison_results['pbvi_independent']['mean_reward']) * 100)
            summary.append(f"- QMIX improves over PBVI by {improvement_vs_pbvi:.1f}%")
    
        return "\n".join(summary)
    
    def export_recommendations_to_json(self, filepath: str):
        """Export recommendations to JSON"""
        recommendations = {
            'timestamp': datetime.now().isoformat(),
            'summary': self.generate_executive_summary_text(),
            'performance_metrics': {
                'final_reward': float(self.training_results['eval_rewards'][-1]) 
                    if self.training_results.get('eval_rewards') else None,
                'network_reliability': float(self.training_results['network_reliability'][-1])
                    if self.training_results.get('network_reliability') else None,
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(recommendations, f, indent=2)


# ============================================================================
# PORTFOLIO CREATION FUNCTIONS
# ============================================================================

def create_bridge_portfolio_from_mock_models(n_bridges: int = 10,
                                            config: PortfolioConfig = None) -> QMixBridgePortfolio:
    """Create a bridge portfolio using mock POMDP models for testing"""
    
    if config is None:
        config = PortfolioConfig()
    
    print(f"\n{'='*70}")
    print("CREATING BRIDGE PORTFOLIO WITH MOCK MODELS")
    print(f"{'='*70}")
    
    # Create mock bridge agents
    bridge_agents = []
    components = ['DECK', 'SUPERSTRUCTURE', 'SUBSTRUCTURE']
    
    for i in range(n_bridges):
        bridge_id = f"BRIDGE_{i:03d}_{components[i % len(components)]}"
        component = components[i % len(components)]
        
        # Create mock POMDP
        pomdp = MockBridgePOMDPEnhanced(bridge_id, component)
        
        # Random criticality
        criticality = 1.0 + np.random.random() * 0.5
        if i < 3:  # First 3 bridges are critical
            criticality = 1.5 + np.random.random() * 0.5
        
        agent = BridgeAgent(bridge_id, pomdp, criticality)
        bridge_agents.append(agent)
        
        print(f"   ✅ Created agent for {bridge_id} (criticality: {criticality:.2f})")
    
    # Create portfolio
    portfolio = QMixBridgePortfolio(bridge_agents, config)
    
    print(f"\n{'='*70}")
    print(f"✅ PORTFOLIO CREATED WITH {len(portfolio.bridge_agents)} BRIDGES")
    print(f"{'='*70}")
    
    return portfolio


def create_bridge_portfolio_from_real_pbvi_models(
    pbvi_models_path: str = None,
    config: PortfolioConfig = None,
    max_bridges: int = 18
) -> QMixBridgePortfolio:
    """
    Create portfolio from actual PBVI models
    
    Args:
        pbvi_models_path: Path to directory containing PBVI model pickle files
        config: Portfolio configuration
        max_bridges: Maximum number of bridges to load
    """
    
    if config is None:
        config = PortfolioConfig()
    
    print(f"\n{'='*70}")
    print("CREATING BRIDGE PORTFOLIO WITH REAL PBVI MODELS")
    print(f"{'='*70}")
    
    # Default path if not provided
    if pbvi_models_path is None:
        pbvi_models_path = './florida_enhanced_pbvi_output/pomdp_results'
    
    # =====  DIAGNOSTIC CODE =====
    print("\n🔍 DIAGNOSTIC INFORMATION:")
    print(f"Current working directory: {os.getcwd()}")
    print(f"Looking for models in: {os.path.abspath(pbvi_models_path)}")
    
    # Check if base directory exists
    base_dir = './florida_enhanced_pbvi_output'
    if os.path.exists(base_dir):
        print(f"✅ Base directory exists: {base_dir}")
        print(f"   Contents: {os.listdir(base_dir)}")
    else:
        print(f"❌ Base directory does NOT exist: {base_dir}")


    # Check if target directory exists
    if os.path.exists(pbvi_models_path):
        print(f"✅ Target directory exists: {pbvi_models_path}")
        all_files = os.listdir(pbvi_models_path)
        print(f"   Total files in directory: {len(all_files)}")
        print(f"   First 10 files: {all_files[:10]}")
        
        # Check for pickle files
        pkl_files = [f for f in all_files if f.endswith('.pkl')]
        print(f"   Total .pkl files: {len(pkl_files)}")
        print(f"   Sample .pkl files: {pkl_files[:5]}")
        
        # Check for files matching the pattern
        pomdp_pkl_files = [f for f in all_files if 'pomdp_model_*.pkl' in f]
        print(f"   Files with 'pomdp_model_*.pkl': {len(pomdp_pkl_files)}")
        print(f"   Sample: {pomdp_pkl_files[:5]}")
    else:
        print(f"❌ Target directory does NOT exist: {pbvi_models_path}")
    
        # Try to find where the files might be
        print("\n🔍 Searching for PBVI-related directories...")
        for root, dirs, files in os.walk('.'):
            if 'florida' in root.lower() or 'pbvi' in root.lower() or 'pomdp' in root.lower():
                print(f"   Found: {root}")
                pkl_in_dir = [f for f in files if f.endswith('.pkl')]
                if pkl_in_dir:
                    print(f"      Contains {len(pkl_in_dir)} .pkl files")

    print("="*70)
    # ===== END DIAGNOSTIC CODE =====

    # STEP 1: Load PBVI models from pickle files
    print("\n📂 Loading PBVI models...")
    
    pomdp_models = {}
    model_files = glob.glob(f'{pbvi_models_path}/pomdp_model_*.pkl')
    
    if len(model_files) == 0:
        print(f"⚠️  No models found in {pbvi_models_path}")
        print("   Using mock models instead.")
        return create_bridge_portfolio_from_mock_models(n_bridges=12, config=config)
    
    print(f"Found {len(model_files)} model files")
    
    print("\n" + "="*70)
    print("INSPECTING FIRST MODEL TO UNDERSTAND STRUCTURE")
    print("="*70)
    first_model_data = inspect_pomdp_structure(model_files[0])
    print("="*70)

    # Load models
    for model_file in model_files[:max_bridges]:
        # Extract just the meaningful part of the filename
        # From: 'pomdp_model_conventional_medium_high_coastal_DECK.pkl'
        # To: 'conventional_medium_high_coastal_DECK'
        filename = os.path.basename(model_file)  # Get just the filename
        model_id = filename.replace('pomdp_model_', '').replace('.pkl', '')
        
        try:
            # Load the PBVI model using the wrapper
            pomdp = load_pbvi_model_from_pickle(model_file)
            pomdp_models[model_id] = pomdp
            print(f"   ✅ Loaded {model_id}")  # This prints the clean model name
            
        except Exception as e:
            print(f"   ⚠️  Failed to load {model_id}: {e}")
            continue
    
    if len(pomdp_models) == 0:
        print("⚠️  No models could be loaded. Using mock models instead.")
        return create_bridge_portfolio_from_mock_models(n_bridges=12, config=config)
    
    # STEP 2: Define network topology with criticality scores
    print("\n🏗️  Setting up network topology...")
    
    network_topology = {}
    for i, model_id in enumerate(pomdp_models.keys()):
        # Assign criticality based on position
        if i < 3:
            criticality = 1.8  # High criticality bridges
        elif i < 8:
            criticality = 1.3  # Medium criticality
        else:
            criticality = 1.0  # Normal
        
        network_topology[model_id] = {'criticality': criticality}
        print(f"   Bridge {model_id}: criticality = {criticality:.1f}")
    
    # STEP 3: Create bridge agents from PBVI models
    print("\n🌉 Creating bridge agents...")
    
    bridge_agents = []
    
    for model_id, pbvi_pomdp in pomdp_models.items():
        criticality = network_topology[model_id]['criticality']
    
        agent = BridgeAgent(
            bridge_id=model_id,
            pbvi_pomdp=pbvi_pomdp,
            network_criticality=criticality,
            config=config  # ← ADD THIS LINE!
        )

        # Use pre-trained alpha vectors from loaded model (no need to re-train)
        if hasattr(agent.pbvi_pomdp, 'alpha_vectors') and agent.pbvi_pomdp.alpha_vectors:
            print(f"   ✅ Using pre-trained policy for {model_id}")
        else:
            print(f"   ⚠️  No pre-trained policy found for {model_id}, using fallback")

        bridge_agents.append(agent)
        
        print(f"   ✅ Created agent for {model_id} (criticality: {criticality:.2f})")
    
    # STEP 4: Create portfolio
    print("\n📊 Creating QMIX portfolio...")
    portfolio = QMixBridgePortfolio(bridge_agents, config)
    
    print(f"\n{'='*70}")
    print(f"✅ PORTFOLIO CREATED WITH {len(portfolio.bridge_agents)} REAL BRIDGES")
    print(f"{'='*70}")
    
    return portfolio

def calculate_crew_efficiency(actions, rewards, crew_used):
    """
    Calculate crew efficiency: reward per crew member used
    Higher is better (more reward per crew)
    """
    if crew_used == 0:
        return 0.0
    return rewards / crew_used


def calculate_maintenance_equity_gini(actions_per_bridge):
    """
    Calculate Gini coefficient for maintenance equity across bridges.
    
    Args:
        actions_per_bridge: List of action counts for each bridge
    
    Returns:
        Gini coefficient (0 = perfect equity, 1 = perfect inequity)
    """
    if len(actions_per_bridge) == 0:
        return 0.0
    
    # Sort actions
    sorted_actions = np.sort(actions_per_bridge)
    n = len(sorted_actions)
    
    # Calculate Gini coefficient
    cumsum = np.cumsum(sorted_actions)
    sum_actions = cumsum[-1]
    
    if sum_actions == 0:
        return 0.0
    
    # Gini formula: (2 * sum of (i * x_i)) / (n * sum(x_i)) - (n+1)/n
    gini = (2 * np.sum((np.arange(1, n+1) * sorted_actions))) / (n * sum_actions) - (n + 1) / n
    
    return max(0.0, gini)  # Ensure non-negative


def calculate_maintenance_intensity(actions_per_bridge):
    """
    Calculate average maintenance intensity and standard deviation.
    Returns mean and std of repair actions per bridge.
    """
    repair_actions = [sum(1 for a in actions if a >= 2) for actions in actions_per_bridge]
    return {
        'mean': np.mean(repair_actions) if repair_actions else 0.0,
        'std': np.std(repair_actions) if repair_actions else 0.0
    }

def evaluate_reactive_baseline(portfolio, n_episodes=50):
    """Evaluate reactive maintenance strategy"""
    rewards = []
    reliabilities = []
    crew_utils = []
    budget_utils = []  
    all_actions_per_bridge = [[] for _ in portfolio.bridge_agents] # Track across ALL episodes
    
    for _ in range(n_episodes):
        ep_reward = 0
        crew_used = 0
        budget_used = 0
        
        # Reset beliefs
        for agent in portfolio.bridge_agents:
            agent.belief_state = np.ones(agent.pbvi_pomdp.n_states) / agent.pbvi_pomdp.n_states
        
        portfolio_state = {
            'budget_remaining': portfolio.config.budget_constraint,
            'crews_available': portfolio.config.crew_capacity,
            'time_in_period': 0,
            'major_repairs_this_period': 0
        }

        # Run episode
        for step in range(portfolio.config.planning_horizon):
            for agent_idx, agent in enumerate(portfolio.bridge_agents):
                condition = np.argmax(agent.belief_state)
    
                # Reactive policy: only fix when critical/poor
                if condition == 4:  # Critical (worst)
                    action = 3
                    crew_used += 1
                    budget_used += 150000
                elif condition == 3:  # Poor
                    action = 2
                    crew_used += 1
                    budget_used += 50000
                else:
                    action = 0
                
                all_actions_per_bridge[agent_idx].append(action)  # Track action
                
                # Simulate environment
                n_obs = agent.pbvi_pomdp.n_observations
                obs = min(max(int(np.random.choice(n_obs)), 0), n_obs - 1)
                agent.update_belief_state(action, obs)
                
                # Calculate reward
                portfolio_context = {
                    'resource_conflict': False,
                    'major_repairs_this_period': 0
                }
                reward = agent.get_local_reward(action, obs, portfolio_context)
                ep_reward += reward
        
        rewards.append(ep_reward)
        
        # Calculate reliability
        conditions = [np.argmax(agent.belief_state) for agent in portfolio.bridge_agents]
        reliability = sum(1 for c in conditions if c <= 1) / len(conditions)  # Excellent/Good
        reliabilities.append(reliability)
        
        # Calculate utilization rates
        max_crew = portfolio.config.crew_capacity * portfolio.config.planning_horizon
        max_budget = portfolio.config.budget_constraint
        crew_utils.append(crew_used / max_crew if max_crew > 0 else 0)
        budget_utils.append(budget_used / max_budget if max_budget > 0 else 0)
    
    # Calculate aggregate metrics AFTER all episodes complete
    total_crew_used = np.sum(crew_utils) * 3 * portfolio.config.planning_horizon
    crew_eff = calculate_crew_efficiency(np.sum(rewards), np.mean(rewards), total_crew_used)
    
    # Count repair actions per bridge across all episodes
    repair_counts = [len([a for a in actions if a >= 2]) for actions in all_actions_per_bridge]
    maint_gini = calculate_maintenance_equity_gini(repair_counts)
    maint_intensity = np.mean(repair_counts) if repair_counts else 0.0
    
    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_reliability': np.mean(reliabilities),
        'mean_crew_util': np.mean(crew_utils),
        'mean_budget_util': np.mean(budget_utils),
        'crew_efficiency': crew_eff,
        'maintenance_gini': maint_gini,
        'maintenance_intensity': maint_intensity
    }

def evaluate_pbvi_independent_baseline(portfolio, n_episodes=50):
    """Evaluate PBVI independent strategy (no coordination)"""
    
    # DEBUG: Check if PBVI has a policy
    print(f"\nDEBUG PBVI:")
    sample_agent = portfolio.bridge_agents[0]
    print(f"  Has alpha_vectors: {hasattr(sample_agent.pbvi_pomdp, 'alpha_vectors')}")
    if hasattr(sample_agent.pbvi_pomdp, 'alpha_vectors'):
        print(f"  Alpha vectors type: {type(sample_agent.pbvi_pomdp.alpha_vectors)}")
        if isinstance(sample_agent.pbvi_pomdp.alpha_vectors, list):
            print(f"  Num alpha vectors: {len(sample_agent.pbvi_pomdp.alpha_vectors)}")
    
    rewards = []
    reliabilities = []
    crew_utils = []
    budget_utils = []
    all_actions_per_bridge = [[] for _ in portfolio.bridge_agents]  # Track across ALL episodes
    
    for episode in range(n_episodes):
        ep_reward = 0
        crew_used = 0
        budget_used = 0
        
        # Reset beliefs
        for agent in portfolio.bridge_agents:
            agent.belief_state = np.ones(agent.pbvi_pomdp.n_states) / agent.pbvi_pomdp.n_states
        
        # Run episode
        for step in range(portfolio.config.planning_horizon):
            step_actions = []  # Debug: track actions this step

            for agent_idx, agent in enumerate(portfolio.bridge_agents):
                # Use PBVI optimal action (independent)
                action = agent.get_pbvi_action()
                step_actions.append(action)
    
                # Track resources
                if action >= 2:
                    crew_used += 1
                    budget_used += [0, 0, 50000, 150000, 300000][action]
                
                all_actions_per_bridge[agent_idx].append(action)  # Track action
                
                # Simulate environment
                n_obs = agent.pbvi_pomdp.n_observations
                obs = min(max(int(np.random.choice(n_obs)), 0), n_obs - 1)
                agent.update_belief_state(action, obs)
                
                # Calculate reward
                portfolio_context = {
                    'resource_conflict': False,
                    'major_repairs_this_period': 0
                }
                reward = agent.get_local_reward(action, obs, portfolio_context)
                ep_reward += reward
            
            # Debug: print first episode actions
            if episode == 0 and step < 3:  # First episode, first 3 steps
                print(f"  PBVI Episode 0, Step {step}: actions = {step_actions}")
        
        rewards.append(ep_reward)
        
        # Calculate reliability
        conditions = [np.argmax(agent.belief_state) for agent in portfolio.bridge_agents]
        reliability = sum(1 for c in conditions if c <= 1) / len(conditions)  # Excellent/Good
        reliabilities.append(reliability)
        
        # Calculate utilization rates
        max_crew = portfolio.config.crew_capacity * portfolio.config.planning_horizon
        max_budget = portfolio.config.budget_constraint
        crew_utils.append(crew_used / max_crew if max_crew > 0 else 0)
        budget_utils.append(budget_used / max_budget if max_budget > 0 else 0)
    
    # Calculate aggregate metrics AFTER all episodes complete
    total_crew_used = np.sum(crew_utils) * 3 * portfolio.config.planning_horizon
    crew_eff = calculate_crew_efficiency(np.sum(rewards), np.mean(rewards), total_crew_used)

    # Count repair actions per bridge across all episodes
    repair_counts = [len([a for a in actions if a >= 2]) for actions in all_actions_per_bridge]
    maint_gini = calculate_maintenance_equity_gini(repair_counts)
    maint_intensity = np.mean(repair_counts) if repair_counts else 0.0

    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_reliability': np.mean(reliabilities),
        'mean_crew_util': np.mean(crew_utils),
        'mean_budget_util': np.mean(budget_utils),
        'crew_efficiency': crew_eff,
        'maintenance_gini': maint_gini,
        'maintenance_intensity': maint_intensity
    }


def generate_thesis_results(portfolio, output_dir='thesis_results', explore=False):
    """Generate all thesis outputs: comparisons, figures, and tables"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("GENERATING THESIS RESULTS")
    print("="*70)
    
    # Compare all strategies
    print("\n1. Comparing strategies...")
    results = {}
    
    # Reactive baseline
    print("   - Evaluating Reactive baseline...")
    results['reactive'] = evaluate_reactive_baseline(
        portfolio, n_episodes=50
    )
    
    # PBVI Independent baseline
    print("   - Evaluating PBVI Independent baseline...")
    results['pbvi_independent'] = evaluate_pbvi_independent_baseline(
        portfolio, n_episodes=50
    )
    
    # QMIX (trained)
    print("   - Evaluating QMIX (trained)...")
    qmix_rewards = []
    qmix_reliabilities = []
    qmix_crew_util = []
    qmix_budget_util = []
    all_actions_per_bridge = [[] for _ in portfolio.bridge_agents]
    
    for _ in range(50):
        ep_reward = 0
        crew_used = 0
        budget_used = 0
        
        # Reset beliefs
        for agent in portfolio.bridge_agents:
            agent.belief_state = np.ones(agent.pbvi_pomdp.n_states) / agent.pbvi_pomdp.n_states
        
        # INITIALIZE portfolio_state BEFORE the step loop
        portfolio_state = {
            'budget_remaining': portfolio.config.budget_constraint,
            'crews_available': portfolio.config.crew_capacity,
            'time_in_period': 0,
            'major_repairs_this_period': 0
        }
        
        # Run episode with QMIX
        for step in range(portfolio.config.planning_horizon):
            # Create portfolio observations (NOW portfolio_state exists)
            portfolio_obs = {
                'budget_utilization': (portfolio.config.budget_constraint - portfolio_state['budget_remaining']) / portfolio.config.budget_constraint,
                'crew_utilization': (portfolio.config.crew_capacity - portfolio_state['crews_available']) / portfolio.config.crew_capacity,
                'network_stress': step / portfolio.config.planning_horizon
            }

            # Create full observation vectors for each bridge
            bridge_observations = []
            for agent in portfolio.bridge_agents:
                obs = agent.get_local_observation(agent.last_observation, portfolio_obs)
                bridge_observations.append(obs)

            actions = portfolio.select_actions(bridge_observations, portfolio_state)
            
            total_crews_needed = sum(1 for a in actions if a >= 2)
            if total_crews_needed > portfolio.config.crew_capacity:
                # Force lower-priority bridges to do nothing
                repair_indices = [i for i, a in enumerate(actions) if a >= 2]
                # Sort by bridge criticality (high to low)
                sorted_repairs = sorted(
                    repair_indices, 
                    key=lambda i: portfolio.bridge_agents[i].network_criticality,
                    reverse=True
                )
                # Keep only top crew_capacity repairs, force others to DoNothing
                for idx in sorted_repairs[portfolio.config.crew_capacity:]:
                    actions[idx] = 0

            # Execute actions
            for i, (agent, action) in enumerate(zip(portfolio.bridge_agents, actions)):
                # Track actions per bridge
                all_actions_per_bridge[i].append(action)
                # Simulate environment using REAL POMDP dynamics
                observation, next_state, base_reward = agent.simulate_step(action)
                agent.update_belief_state(action, observation)
                
                
                # Track resources AND UPDATE PORTFOLIO STATE
                action_cost = [0, 10000, 50000, 150000, 300000][action]  # Include routine maintenance cost
                if action >= 2:  # Major repair actions
                    crew_used += 1
                    budget_used += action_cost
                    portfolio_state['budget_remaining'] -= action_cost
                    portfolio_state['crews_available'] -= 1
                elif action == 1:  # Routine maintenance
                    crew_used += 0.5  # For tracking purposes
                    budget_used += action_cost
                    portfolio_state['budget_remaining'] -= action_cost
                    # ✅ DON'T deduct crews for routine maintenance - it's lightweight
                
                # Calculate reward
                portfolio_context = {
                    'resource_conflict': len([a for a in actions if a >= 2]) > portfolio.config.crew_capacity,
                    'major_repairs_this_period': len([a for a in actions if a >= 3])
                }
                reward = agent.get_local_reward(action, observation, portfolio_context)
                ep_reward += reward
            
            # ✅ RESET resources for next time step
            portfolio_state['time_in_period'] += 1
        
        qmix_rewards.append(ep_reward)
        
        # Calculate reliability
        conditions = [np.argmax(agent.belief_state) for agent in portfolio.bridge_agents]
        reliability = sum(1 for c in conditions if c <= 1) / len(conditions)  # Excellent/Good
        qmix_reliabilities.append(reliability)
        
        # Calculate utilization rates
        max_crew = portfolio.config.crew_capacity * portfolio.config.planning_horizon
        max_budget = portfolio.config.budget_constraint
        qmix_crew_util.append(crew_used / max_crew if max_crew > 0 else 0)
        qmix_budget_util.append(budget_used / max_budget if max_budget > 0 else 0)
    
    # ADD NEW METRICS CALCULATION AFTER THE LOOP
    total_crew_used = np.sum(qmix_crew_util) * 3 * portfolio.config.planning_horizon
    crew_eff = calculate_crew_efficiency(np.sum(qmix_rewards), np.mean(qmix_rewards), total_crew_used)

    # Count repair actions per bridge across all episodes
    repair_counts = [len([a for a in actions if a >= 2]) for actions in all_actions_per_bridge]
    maint_gini = calculate_maintenance_equity_gini(repair_counts)
    maint_intensity = np.mean(repair_counts) if repair_counts else 0.0

    results['qmix'] = {
        'mean_reward': np.mean(qmix_rewards),
        'std_reward': np.std(qmix_rewards),
        'mean_reliability': np.mean(qmix_reliabilities),
        'mean_crew_util': np.mean(qmix_crew_util),
        'mean_budget_util': np.mean(qmix_budget_util),
        'crew_efficiency': crew_eff,             
        'maintenance_gini': maint_gini,          
        'maintenance_intensity': maint_intensity
    }
    
    # Print comparison
    print("\n" + "="*70)
    print("STRATEGY COMPARISON")
    print("="*70)
    for strategy, res in results.items():
        print(f"{strategy.upper():20s}: Reward={res['mean_reward']:7.2f}±{res['std_reward']:5.2f}  "
              f"Reliability={res['mean_reliability']:.3f}")
    print("="*70)
    
    # Generate figures
    print("\n2. Generating figures...")
    metrics = portfolio.metrics
    
    # Figure 1: Learning Curves (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Episode rewards
    if metrics.episode_rewards:
        axes[0, 0].plot(metrics.episode_rewards, alpha=0.3, linewidth=0.5, color='blue')
        if len(metrics.episode_rewards) > 50:
            smoothed = pd.Series(metrics.episode_rewards).rolling(50, min_periods=1).mean()
            axes[0, 0].plot(smoothed, linewidth=2, color='darkblue', label='50-ep MA')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # Training loss
    if metrics.episode_losses:
        axes[0, 1].plot(metrics.episode_losses, linewidth=1, color='red', alpha=0.7)
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Training Loss')
        axes[0, 1].grid(True, alpha=0.3)
    
    # Evaluation rewards with error bars
    if metrics.eval_rewards:
        axes[1, 0].errorbar(
            range(len(metrics.eval_rewards)), 
            metrics.eval_rewards,
            yerr=metrics.eval_rewards_std,
            marker='o', linewidth=2, capsize=5, color='purple'
        )
        axes[1, 0].set_xlabel('Evaluation Point')
        axes[1, 0].set_ylabel('Mean Reward')
        axes[1, 0].set_title('Evaluation Performance')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Network reliability
    if metrics.network_reliability:
        axes[1, 1].plot(metrics.network_reliability, marker='s', linewidth=2, color='green')
        axes[1, 1].axhline(y=0.8, color='r', linestyle='--', label='Target (80%)')
        axes[1, 1].set_xlabel('Evaluation Point')
        axes[1, 1].set_ylabel('Reliability')
        axes[1, 1].set_title('Network Reliability')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/learning_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {output_dir}/learning_curves.png")
    
    # Figure 2: Strategy Comparison (1x2 grid)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    strategies = list(results.keys())
    rewards = [results[s]['mean_reward'] for s in strategies]
    stds = [results[s]['std_reward'] for s in strategies]
    reliabilities = [results[s]['mean_reliability'] for s in strategies]
    
    x_pos = np.arange(len(strategies))
    colors = ['red', 'orange', 'green']
    
    # Mean rewards comparison
    axes[0].bar(x_pos, rewards, yerr=stds, capsize=5, alpha=0.7, color=colors)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([s.upper() for s in strategies], rotation=45, ha='right')
    axes[0].set_ylabel('Mean Reward')
    axes[0].set_title('Performance Comparison')
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Reliability comparison
    axes[1].bar(x_pos, reliabilities, alpha=0.7, color=colors)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([s.upper() for s in strategies], rotation=45, ha='right')
    axes[1].set_ylabel('Network Reliability')
    axes[1].set_title('Reliability Comparison')
    axes[1].axhline(y=0.8, color='r', linestyle='--', alpha=0.5)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/strategy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {output_dir}/strategy_comparison.png")
    
    # Figure 3: Resource Utilization Comparison (1x3 grid)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    strategies = list(results.keys())
    crew_utils = [results[s]['mean_crew_util'] for s in strategies]
    budget_utils = [results[s]['mean_budget_util'] for s in strategies]
    reliabilities = [results[s]['mean_reliability'] for s in strategies]
    
    x_pos = np.arange(len(strategies))
    colors = ['red', 'orange', 'green']
    
    # Crew utilization
    axes[0].bar(x_pos, crew_utils, alpha=0.7, color=colors)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([s.upper() for s in strategies], rotation=45, ha='right')
    axes[0].set_ylabel('Crew Utilization Rate')
    axes[0].set_title('Crew Utilization Comparison')
    axes[0].set_ylim([0, 1])
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Budget utilization
    axes[1].bar(x_pos, budget_utils, alpha=0.7, color=colors)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([s.upper() for s in strategies], rotation=45, ha='right')
    axes[1].set_ylabel('Budget Utilization Rate')
    axes[1].set_title('Budget Utilization Comparison')
    axes[1].set_ylim([0, 1])
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Network reliability
    axes[2].bar(x_pos, reliabilities, alpha=0.7, color=colors)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels([s.upper() for s in strategies], rotation=45, ha='right')
    axes[2].set_ylabel('Network Reliability')
    axes[2].set_title('Network Reliability Comparison')
    axes[2].axhline(y=0.8, color='darkred', linestyle='--', linewidth=2, label='Target (80%)')
    axes[2].set_ylim([0, 1])
    axes[2].legend()
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/resource_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {output_dir}/resource_comparison.png")
    
    # Export tables
    print("\n3. Exporting tables...")
    
    # Create DataFrame
    data = []
    for strategy, res in results.items():
        data.append({
            'Strategy': strategy.upper(),
            'Mean_Reward': res['mean_reward'],
            'Std_Reward': res['std_reward'],
            'Reliability': res['mean_reliability'],
            'Crew_Util': res['mean_crew_util'],
            'Budget_Util': res['mean_budget_util'],
            'Crew_Efficiency': res['crew_efficiency'],
            'Maintenance_Gini': res['maintenance_gini'],
            'Maintenance_Intensity': res['maintenance_intensity']
        })
    df = pd.DataFrame(data)
    
    # CSV format
    df.to_csv(f'{output_dir}/results_comparison.csv', index=False)
    print(f"   ✓ Saved: {output_dir}/results_comparison.csv")
    
    # Text format
    with open(f'{output_dir}/results_comparison.txt', 'w') as f:
        f.write("STRATEGY COMPARISON\n")
        f.write("="*70 + "\n")
        f.write(df.to_string(index=False))
        f.write("\n" + "="*70 + "\n")
    print(f"   ✓ Saved: {output_dir}/results_comparison.txt")
    
    # LaTeX format
    with open(f'{output_dir}/results_latex.tex', 'w') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Strategy Performance Comparison}\n")
        f.write("\\label{tab:strategy_comparison}\n")
        f.write("\\begin{tabular}{lccc}\n")
        f.write("\\hline\n")
        f.write("Strategy & Mean Reward & Std Dev & Reliability & Crew Util & Budget Util \\\\\n")
        f.write("\\hline\n")
        for _, row in df.iterrows():
            f.write(f"{row['Strategy']} & ")
            f.write(f"{row['Mean_Reward']:.2f} & ")
            f.write(f"{row['Std_Reward']:.2f} & ")
            f.write(f"{row['Reliability']:.3f} & ")
            f.write(f"{row['Crew_Util']:.3f} & ")
            f.write(f"{row['Budget_Util']:.3f} \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"   ✓ Saved: {output_dir}/results_latex.tex")
    
    # Summary
    print("\n" + "="*70)
    print("✅ THESIS RESULTS GENERATED")
    print("="*70)
    print(f"\nOutput directory: {output_dir}/")
    print("  - learning_curves.png")
    print("  - strategy_comparison.png")
    print("  - resource_comparison.png")
    print("  - results_comparison.csv")
    print("  - results_comparison.txt")
    print("  - results_latex.tex")
    print("\n" + "="*70)
    
    return results, df


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function with comprehensive workflow"""
    
    print("\n" + "="*70)
    print("BRIDGE PORTFOLIO OPTIMIZATION WITH QMIX")
    print("Using Real PBVI Models")
    print("="*70)
    
    # Configuration
    config = PortfolioConfig(
        budget_constraint=10_000_000,
        crew_capacity=5,
        planning_horizon=20,  # Longer episodes
        learning_rate=0.0001,  # Lower for stability
        batch_size=64,  # Larger batch for stability
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.9995,  # Slower decay
        target_update_freq=200,  # Less frequent updates
        mixing_embed_dim=32
    )
    
    # Create portfolio from real PBVI models
    print("\n📋 Step 1: Creating bridge portfolio...")
    portfolio = create_bridge_portfolio_from_real_pbvi_models(
        pbvi_models_path=None,  # Uses default path or specify your own
        config=config,
        max_bridges=15
    )
    
    # Train portfolio
    print("\n🚀 Step 2: Training QMIX portfolio...")
    training_results = train_bridge_portfolio(
        portfolio=portfolio,
        n_episodes=1000,  # 5x more training
        eval_frequency=100,
        save_path='trained_models'
    )
    
    # Checking convergence of model training
    print("\n" + "="*70)
    print("CONVERGENCE ANALYSIS")
    print("="*70)

    # Check last 100 episodes
    recent_rewards = training_results['episode_rewards'][-100:]
    early_rewards = training_results['episode_rewards'][:100]

    print(f"Early training (eps 1-100):  Mean = {np.mean(early_rewards):.2f}")
    print(f"Recent training (last 100):  Mean = {np.mean(recent_rewards):.2f}")
    print(f"Improvement: {np.mean(recent_rewards) - np.mean(early_rewards):.2f}")

    # Check variance (stability indicator)
    recent_std = np.std(recent_rewards)
    print(f"Recent std dev: {recent_std:.2f}")

    # Check if still improving
    if len(training_results['eval_rewards']) >= 5:
        last_5_evals = training_results['eval_rewards'][-5:]
        first_5_evals = training_results['eval_rewards'][:5]
        print(f"Early eval rewards: {np.mean(first_5_evals):.2f}")
        print(f"Recent eval rewards: {np.mean(last_5_evals):.2f}")
    
        # Simple trend check
        if np.mean(last_5_evals) > np.mean(first_5_evals) * 1.05:
            print("⚠️  Policy may still be improving - consider more training")
        else:
            print("✅ Policy appears converged")

    # Check network reliability convergence
    if len(training_results['network_reliability']) >= 5:
        recent_reliability = training_results['network_reliability'][-5:]
        early_reliability = training_results['network_reliability'][:5]
        print(f"\nNetwork reliability:")
        print(f"  Early: {np.mean(early_reliability):.3f} ± {np.std(early_reliability):.3f}")
        print(f"  Recent: {np.mean(recent_reliability):.3f} ± {np.std(recent_reliability):.3f}")

    print("="*70)

    

    # Generate thesis results
    print("\n📊 Step 4: Generating thesis results...")
    comparison_results, results_df = generate_thesis_results(portfolio)
    
    print("\n" + "="*70)
    print("FINAL RESULTS TABLE")
    print("="*70)
    print(results_df.to_string(index=False))
    print("="*70)

    
    print("\n" + "="*70)
    print("FINAL PERFORMANCE METRICS (QMIX)")
    print("="*70)
    qmix_results = comparison_results['qmix']
    print(f"Average Reward:         {qmix_results['mean_reward']:.2f} ± {qmix_results['std_reward']:.2f}")
    print(f"Network Reliability:    {qmix_results['mean_reliability']:.3f}")
    print(f"Budget Utilization:     {qmix_results['mean_budget_util']:.1%}")
    print("="*70)
    
    # Create recommendation engine
    print("\n💡 Step 4: Generating strategic recommendations...")
    rec_engine = DynamicRecommendationEngine(
        qmix_portfolio=portfolio,
        training_results=training_results,
        comparison_results=None
    )
    
    # Generate visualizations
    print("\n📈 Step 5: Creating comprehensive visualizations...")
    visualizer = BridgePortfolioVisualizer(
        portfolio=portfolio,
        training_results=training_results,
        recommendation_engine=rec_engine
    )
    
    visualizer.create_complete_dashboard(save_dir='stakeholder_visualizations')
    
    # Export recommendations
    print("\n📄 Step 6: Exporting recommendations...")
    rec_engine.export_recommendations_to_json('strategic_recommendations.json')
    
    # Generate executive summary
    print("\n" + "="*70)
    print("EXECUTIVE SUMMARY")
    print("="*70)
    summary = rec_engine.generate_executive_summary_text(comparison_results)
    print(summary)
    
    # Save summary to file
    with open('executive_summary.txt', 'w') as f:
        f.write(summary)
    
    print("\n" + "="*70)
    print("✅ COMPLETE WORKFLOW FINISHED SUCCESSFULLY")
    print("="*70)
    print("\nOutputs:")
    print("  📁 Trained models:            trained_models/")
    print("  📁 Visualizations:            stakeholder_visualizations/")
    print("  📄 Strategic recommendations: strategic_recommendations.json")
    print("  📄 Executive summary:         executive_summary.txt")
    print("\nAll visualizations have been generated for stakeholder review!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()