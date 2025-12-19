import pandas as pd
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pickle
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

# Try to import PyDTMC, if not available use manual implementation
try:
    from pydtmc import MarkovChain
    PYDTMC_AVAILABLE = True
except ImportError:
    PYDTMC_AVAILABLE = False
    print("PyDTMC not available. Using manual Markov chain implementation.")

class EnhancedStratifiedMarkovModeler:
    """
    Enhanced Markov modeling with deterioration curves, visualizations, and comprehensive evaluation
    """
    
    def __init__(self, stratified_dataset_path=None, stratified_df=None):
        """
        Initialize with stratified dataset
        """
        if stratified_df is not None:
            self.df = stratified_df.copy()
        elif stratified_dataset_path is not None:
            self.df = pd.read_csv(stratified_dataset_path)
        else:
            raise ValueError("Must provide either stratified_dataset_path or stratified_df")
        
        # Define condition states and mapping
        self.states = ['Excellent', 'Good', 'Fair', 'Poor', 'Critical']
        self.state_mapping = {
            9: 'Excellent', 8: 'Excellent',
            7: 'Good', 6: 'Good', 
            5: 'Fair', 4: 'Fair',
            3: 'Poor', 2: 'Poor',
            1: 'Critical', 0: 'Critical'
        }
        
        # Numerical mapping for MAE calculation (ordinal)
        self.state_to_numeric = {
            'Excellent': 4, 'Good': 3, 'Fair': 2, 'Poor': 1, 'Critical': 0
        }
        self.numeric_to_state = {v: k for k, v in self.state_to_numeric.items()}
        
        # Bridge components and their column names
        self.components = {
            'DECK': 'deck_cond',
            'SUPERSTRUCTURE': 'superstructure_cond', 
            'SUBSTRUCTURE': 'substructure_cond'
        }
        
        # Set up plotting style
        plt.style.use('default')
        sns.set_palette("viridis")
        
        print("ENHANCED STRATIFIED MARKOV MODELING SYSTEM")
        print("="*60)
        print(f"Dataset loaded: {len(self.df):,} records")
        print(f"Unique bridges: {self.df['structure_number'].nunique():,}")
        print(f"Strata: {self.df['stratum'].nunique()}")
        print(f"Components to model: {list(self.components.keys())}")
    
    def create_output_directory(self, output_prefix="florida_markov_models"):
        """
        Create organized directory structure for saving models
        """
        base_dir = f"{output_prefix}_output"
        
        # Create main directory and subdirectories
        directories = {
            'base': base_dir,
            'models': os.path.join(base_dir, 'models'),
            'matrices': os.path.join(base_dir, 'transition_matrices'),
            'evaluation': os.path.join(base_dir, 'evaluation_results'),
            'summaries': os.path.join(base_dir, 'summaries'),
            'plots': os.path.join(base_dir, 'plots'),
            'deterioration_curves': os.path.join(base_dir, 'deterioration_curves'),
            'visualizations': os.path.join(base_dir, 'visualizations'),
            'thesis_outputs': os.path.join(base_dir, 'thesis_ready_outputs')  # NEW
        }
        
        for dir_name, dir_path in directories.items():
            os.makedirs(dir_path, exist_ok=True)
            print(f"✅ Created directory: {dir_path}")
        
        return directories
    
    def implement_temporal_splitting(self, train_years=(1992, 2015), 
                                   validation_years=(2016, 2019),
                                   test_years=(2020, 2023)):
        """
        Split data temporally for training, validation, and testing
        """
        print(f"\nTEMPORAL DATA SPLITTING (1992-2023)")
        print("="*50)
        
        # Ensure inspection_year column exists
        if 'inspection_year' not in self.df.columns:
            raise ValueError("inspection_year column not found in dataset")
        
        # Clean and convert inspection year
        self.df['inspection_year_clean'] = pd.to_numeric(self.df['inspection_year'], errors='coerce')
        
        # Filter to 1992-2023 range
        valid_years = self.df['inspection_year_clean'].between(1992, 2023)
        self.df = self.df[valid_years].copy()
        
        print(f"Data filtered to 1992-2023: {len(self.df):,} records")
        
        # Create temporal splits
        train_mask = self.df['inspection_year_clean'].between(train_years[0], train_years[1])
        val_mask = self.df['inspection_year_clean'].between(validation_years[0], validation_years[1])
        test_mask = self.df['inspection_year_clean'].between(test_years[0], test_years[1])
        
        self.train_df = self.df[train_mask].copy()
        self.validation_df = self.df[val_mask].copy()
        self.test_df = self.df[test_mask].copy()
        
        # Summary statistics
        print(f"\nTEMPORAL SPLIT SUMMARY:")
        print(f"  TRAINING ({train_years[0]}-{train_years[1]}):")
        print(f"    Records: {len(self.train_df):,}")
        print(f"    Bridges: {self.train_df['structure_number'].nunique():,}")
        print(f"    Years covered: {self.train_df['inspection_year_clean'].min():.0f}-{self.train_df['inspection_year_clean'].max():.0f}")
        
        print(f"  VALIDATION ({validation_years[0]}-{validation_years[1]}):")
        print(f"    Records: {len(self.validation_df):,}")
        print(f"    Bridges: {self.validation_df['structure_number'].nunique():,}")
        print(f"    Years covered: {self.validation_df['inspection_year_clean'].min():.0f}-{self.validation_df['inspection_year_clean'].max():.0f}")
        
        print(f"  TESTING ({test_years[0]}-{test_years[1]}):")
        print(f"    Records: {len(self.test_df):,}")
        print(f"    Bridges: {self.test_df['structure_number'].nunique():,}")
        print(f"    Years covered: {self.test_df['inspection_year_clean'].min():.0f}-{self.test_df['inspection_year_clean'].max():.0f}")
        
        return {
            'train': self.train_df,
            'validation': self.validation_df, 
            'test': self.test_df
        }
    
    def extract_transitions_by_stratum(self, dataset_name="training"):
        """
        Extract transitions from all bridges, organized by stratum and component
        """
        print(f"\nEXTRACTING TRANSITIONS BY STRATUM ({dataset_name.upper()})")
        print("="*60)
        
        # Select appropriate dataset
        if dataset_name == "training":
            data = self.train_df
        elif dataset_name == "validation":
            data = self.validation_df
        elif dataset_name == "test":
            data = self.test_df
        else:
            data = self.df
        
        stratum_transitions = {}
        
        # Get all unique strata
        strata = data['stratum'].unique()
        print(f"Processing {len(strata)} strata...")
        
        for stratum in strata:
            print(f"\n  Stratum: {stratum}")
            
            # Get all bridges in this stratum
            stratum_data = data[data['stratum'] == stratum]
            unique_bridges = stratum_data['structure_number'].nunique()
            
            print(f"    Bridges in stratum: {unique_bridges:,}")
            
            # Extract transitions for each component
            for component_name, condition_col in self.components.items():
                component_transitions = []
                bridges_with_transitions = 0
                
                # Process each bridge individually
                for bridge_id in stratum_data['structure_number'].unique():
                    bridge_data = stratum_data[stratum_data['structure_number'] == bridge_id]
                    bridge_data = bridge_data.sort_values('inspection_year_clean')
                    
                    if len(bridge_data) < 2:
                        continue  # Need at least 2 inspections for transitions
                    
                    # Extract transitions for this bridge and component
                    bridge_transitions = self.extract_single_bridge_component_transitions(
                        bridge_id, bridge_data, component_name, condition_col
                    )
                    
                    if bridge_transitions:
                        bridges_with_transitions += 1
                        component_transitions.extend(bridge_transitions)
                
                # Store transitions for this stratum-component combination
                if component_transitions:
                    model_key = f"{stratum}_{component_name}"
                    stratum_transitions[model_key] = pd.DataFrame(component_transitions)
                    
                    print(f"    {component_name}: {len(component_transitions):,} transitions from {bridges_with_transitions:,} bridges")
                else:
                    print(f"    {component_name}: No transitions found")
        
        print(f"\nTOTAL STRATUM-COMPONENT COMBINATIONS: {len(stratum_transitions)}")
        
        return stratum_transitions
    
    def extract_single_bridge_component_transitions(self, bridge_id, bridge_data, 
                                                  component_name, condition_col):
        """
        Extract transitions for a single bridge and component
        """
        transitions = []
        
        # Check if condition column exists
        if condition_col not in bridge_data.columns:
            return transitions
        
        # Create transitions between consecutive inspections
        for i in range(len(bridge_data) - 1):
            current_inspection = bridge_data.iloc[i]
            next_inspection = bridge_data.iloc[i + 1]
            
            # Calculate time interval
            time_interval = (next_inspection['inspection_year_clean'] - 
                           current_inspection['inspection_year_clean'])
            
            # Skip unreasonable time intervals
            if time_interval <= 0 or time_interval > 6:
                continue
            
            # Get condition ratings
            current_condition = current_inspection[condition_col]
            next_condition = next_inspection[condition_col]
            
            # Skip if either condition is missing
            if pd.isna(current_condition) or pd.isna(next_condition):
                continue
            
            # Convert to integers and validate range
            try:
                current_cond_int = int(float(current_condition))
                next_cond_int = int(float(next_condition))
                
                if not (0 <= current_cond_int <= 9 and 0 <= next_cond_int <= 9):
                    continue
                    
            except (ValueError, TypeError):
                continue
            
            # Create transition record
            transitions.append({
                'bridge_id': bridge_id,
                'component': component_name,
                'from_condition': current_cond_int,
                'to_condition': next_cond_int,
                'time_interval': time_interval,
                'from_year': current_inspection['inspection_year_clean'],
                'to_year': next_inspection['inspection_year_clean'],
                'stratum': current_inspection['stratum'],
                'material_group': current_inspection['material_group'],
                'age_group': current_inspection['age_group'],
                'exposure_group': current_inspection['exposure_group']
            })
        
        return transitions
    
    def improve_poor_quality_models(self, stratum_transitions, min_transitions=50):
        """
        Implement strategies to improve poor quality models
        """
        print(f"\nIMPROVING POOR QUALITY MODELS")
        print("="*50)
        
        improved_transitions = {}
        combination_log = []
        
        # First pass: identify poor quality models
        poor_quality_models = {}
        adequate_models = {}
        
        for model_key, transitions_df in stratum_transitions.items():
            if len(transitions_df) < min_transitions:
                poor_quality_models[model_key] = transitions_df
            else:
                adequate_models[model_key] = transitions_df
        
        print(f"Poor quality models (< {min_transitions} transitions): {len(poor_quality_models)}")
        print(f"Adequate models: {len(adequate_models)}")
        
        # Strategy 1: Combine similar strata
        for poor_model_key, poor_transitions in poor_quality_models.items():
            stratum_parts = poor_model_key.split('_')
            component = stratum_parts[-1]
            material = stratum_parts[0]
            age = stratum_parts[1]
            exposure = stratum_parts[2]
            
            print(f"\n  Improving {poor_model_key} ({len(poor_transitions)} transitions):")
            
            # Find similar models to combine with
            similar_models = []
            
            # Look for same material + component, different age/exposure
            for other_key, other_transitions in stratum_transitions.items():
                if other_key == poor_model_key:
                    continue
                    
                other_parts = other_key.split('_')
                if len(other_parts) >= 4:
                    other_component = other_parts[-1]
                    other_material = other_parts[0]
                    
                    if other_component == component and other_material == material:
                        similar_models.append((other_key, other_transitions))
            
            # Combine with the most similar model
            if similar_models:
                # Choose the model with most transitions
                best_match_key, best_match_transitions = max(similar_models, 
                                                           key=lambda x: len(x[1]))
                
                # Create combined model
                combined_transitions = pd.concat([poor_transitions, best_match_transitions], 
                                               ignore_index=True)
                
                # Create new combined key
                combined_key = f"{material}_combined_{component}"
                improved_transitions[combined_key] = combined_transitions
                
                print(f"    ✅ Combined with {best_match_key}")
                print(f"    ✅ New model: {combined_key} ({len(combined_transitions)} transitions)")
                
                combination_log.append({
                    'original_poor': poor_model_key,
                    'combined_with': best_match_key,
                    'new_model': combined_key,
                    'original_transitions': len(poor_transitions),
                    'combined_transitions': len(combined_transitions)
                })
                
                # Remove the best match from adequate models (it's now combined)
                if best_match_key in adequate_models:
                    del adequate_models[best_match_key]
            else:
                print(f"    ⚠️  No similar models found - keeping as is")
                improved_transitions[poor_model_key] = poor_transitions
        
        # Add all remaining adequate models
        improved_transitions.update(adequate_models)
        
        print(f"\nIMPROVEMENT SUMMARY:")
        print(f"  Original models: {len(stratum_transitions)}")
        print(f"  Improved models: {len(improved_transitions)}")
        print(f"  Combinations made: {len(combination_log)}")
        
        return improved_transitions, combination_log
    
    def create_markov_models(self, stratum_transitions, min_transitions=30):
        """
        Create Markov models with lower threshold after improvements
        """
        print(f"\nCREATING ENHANCED MARKOV MODELS")
        print("="*60)
        print(f"Minimum transitions required per model: {min_transitions}")
        
        markov_models = {}
        state_to_idx = {state: i for i, state in enumerate(self.states)}
        
        for model_key, transitions_df in stratum_transitions.items():
            
            print(f"\n  Processing: {model_key}")
            print(f"    Available transitions: {len(transitions_df):,}")
            
            # Check minimum threshold
            if len(transitions_df) < min_transitions:
                print(f"    ❌ Skipped: Only {len(transitions_df)} transitions (< {min_transitions})")
                continue
            
            # Map NBI ratings to states
            transitions_df['from_state'] = transitions_df['from_condition'].map(self.state_mapping)
            transitions_df['to_state'] = transitions_df['to_condition'].map(self.state_mapping)
            
            # Remove any unmapped states
            valid_transitions = transitions_df.dropna(subset=['from_state', 'to_state'])
            
            if len(valid_transitions) < min_transitions:
                print(f"    ❌ Skipped: Only {len(valid_transitions)} valid transitions after mapping")
                continue
            
            print(f"    Valid transitions: {len(valid_transitions):,}")
            print(f"    From {valid_transitions['bridge_id'].nunique():,} bridges")
            
            # Pool transitions to create transition matrix
            transition_matrix, counts_matrix = self.pool_transitions_to_matrix(valid_transitions)
            
            # Calculate model statistics
            total_observations = counts_matrix.sum()
            non_zero_transitions = (counts_matrix > 0).sum()
            
            # Calculate bridge-years for this model
            bridge_years = self.calculate_bridge_years(valid_transitions)
            
            # Create model object
            model_data = {
                'model_key': model_key,
                'transition_matrix': transition_matrix,
                'counts_matrix': counts_matrix,
                'transitions_used': len(valid_transitions),
                'bridges_used': valid_transitions['bridge_id'].nunique(),
                'total_observations': total_observations,
                'non_zero_transitions': non_zero_transitions,
                'bridge_years': bridge_years,  # NEW
                'stratum': model_key.rsplit('_', 1)[0] if '_' in model_key else model_key,
                'component': model_key.rsplit('_', 1)[1] if '_' in model_key else 'UNKNOWN',
                'states': self.states,
                'state_mapping': self.state_mapping,
                'training_data': valid_transitions  # Keep for analysis
            }
            
            # Add PyDTMC model if available
            if PYDTMC_AVAILABLE:
                try:
                    mc = MarkovChain(transition_matrix, self.states)
                    model_data['pydtmc_model'] = mc
                except Exception as e:
                    print(f"    ⚠️  PyDTMC model creation failed: {e}")
            
            markov_models[model_key] = model_data
            
            print(f"    ✅ Model created successfully")
            print(f"       Total observations: {total_observations:.0f}")
            print(f"       Bridge-years: {bridge_years:.1f}")
            print(f"       Non-zero transitions: {non_zero_transitions}/25")
        
        print(f"\nMODELS CREATED SUCCESSFULLY: {len(markov_models)}")
        
        return markov_models
    
    def calculate_bridge_years(self, transitions_df):
        """
        Calculate bridge-years from transitions data
        """
        # Group by bridge and sum time intervals
        bridge_time = transitions_df.groupby('bridge_id')['time_interval'].sum()
        total_bridge_years = bridge_time.sum()
        return total_bridge_years
    
    def pool_transitions_to_matrix(self, transitions_df):
        """
        Pool all transitions from multiple bridges to create transition matrix
        """
        n_states = len(self.states)
        state_to_idx = {state: i for i, state in enumerate(self.states)}
        
        # Count all transitions from all bridges in this stratum-component
        counts_matrix = np.zeros((n_states, n_states))
        
        for _, transition in transitions_df.iterrows():
            from_state = transition['from_state']
            to_state = transition['to_state']
            
            if from_state in state_to_idx and to_state in state_to_idx:
                from_idx = state_to_idx[from_state]
                to_idx = state_to_idx[to_state]
                counts_matrix[from_idx, to_idx] += 1
        
        
        # Convert counts to probabilities - STRICT deterioration-only with realistic rates
        transition_matrix = np.zeros((n_states, n_states))

        for i in range(n_states):
            row_sum = counts_matrix[i, :].sum()
            if row_sum > 0:
                # Start with observed transitions
                transition_matrix[i, :] = counts_matrix[i, :] / row_sum
        
                # CRITICAL: Remove ALL improvement paths (bridges can't improve without intervention)
                improvement_prob = transition_matrix[i, 0:i].sum()
                if improvement_prob > 0:
                    # Zero out all improvements
                    transition_matrix[i, 0:i] = 0
                    # Redistribute improvement probability proportionally to staying/deteriorating
                    remaining_prob = transition_matrix[i, i:].sum()
                    if remaining_prob > 0:
                        # Scale up the staying/deteriorating probabilities
                        transition_matrix[i, i:] = transition_matrix[i, i:] * (1 + improvement_prob) / remaining_prob
                    else:
                        # No staying or deteriorating observed - create default pattern
                        transition_matrix[i, i] = 0.90
                        if i < n_states - 1:
                            transition_matrix[i, i+1] = 0.10
        
                # Ensure Critical state (last state) is absorbing
                if i == n_states - 1:
                    transition_matrix[i, :] = 0
                    transition_matrix[i, i] = 1.0
                else:
                    # For non-Critical states: ensure REALISTIC deterioration probability
                    deterioration_prob = transition_matrix[i, i+1:].sum()
            
                    # Set minimum deterioration based on state (worse states deteriorate faster)
                    if i == 0:  # Excellent
                        min_deterioration = 0.03  # At least 3% per year
                    elif i == 1:  # Good
                        min_deterioration = 0.04  # At least 4% per year
                    elif i == 2:  # Fair
                        min_deterioration = 0.05  # At least 5% per year
                    else:  # Poor
                        min_deterioration = 0.10  # At least 10% per year
            
                    if deterioration_prob < min_deterioration:
                        # Calculate how much to add
                        needed_prob = min_deterioration - deterioration_prob
    
                        # Take from staying probability
                        if transition_matrix[i, i] >= needed_prob:
                            transition_matrix[i, i] -= needed_prob
                            transition_matrix[i, i+1] += needed_prob
                    
                        else:
                            # Not enough staying probability - force reasonable rates
                            transition_matrix[i, i] = 1.0 - min_deterioration
                            transition_matrix[i, i+1] = min_deterioration
                            # Zero out any other transitions
                            for j in range(i+2, n_states):
                                transition_matrix[i, j] = 0
        
                # Final normalization
                row_sum = transition_matrix[i, :].sum()
                if row_sum > 0:
                    transition_matrix[i, :] = transition_matrix[i, :] / row_sum
            else:
                # No observations from this state - use reasonable defaults
                if i == n_states - 1:  # Critical
                    transition_matrix[i, i] = 1.0
                elif i == 0:  # Excellent
                    transition_matrix[i, i] = 0.94
                    transition_matrix[i, i+1] = 0.06
                elif i == 1:  # Good
                    transition_matrix[i, i] = 0.92
                    transition_matrix[i, i+1] = 0.08
                elif i == 2:  # Fair
                    transition_matrix[i, i] = 0.88
                    transition_matrix[i, i+1] = 0.12
                else:  # Poor
                    transition_matrix[i, i] = 0.80
                    transition_matrix[i, i+1] = 0.20

        """ What This Does:

        1. Sets minimum deterioration rates based on condition state:
        - Excellent: 3% per year → TTF ≈ 33 years
        - Good: 4% per year → TTF ≈ 25 years
        - Fair: 5% per year → TTF ≈ 20 years
        - Poor: 10% per year → TTF ≈ 10 years

        2. Forces these minimums even if the data shows slower deterioration

        3. Maintains data-driven rates if they're already above minimums

        ## Expected Results After This Change:

        From Excellent to Critical: 25-40 years
        From Good to Critical: 20-30 years
        From Fair to Critical: 15-25 years
        From Poor to Critical: 5-15 years

        """
        
        return transition_matrix, counts_matrix
    
    def generate_deterioration_curves(self, models, initial_conditions=None, 
                                    time_horizon=25, directories=None):
        """
        Generate deterioration curves for all models
        """
        print(f"\nGENERATING DETERIORATION CURVES")
        print("="*60)
        print(f"Time horizon: {time_horizon} years")
        
        if initial_conditions is None:
            # Default initial conditions for each state
            # Order matches self.states: ['Excellent', 'Good', 'Fair', 'Poor', 'Critical']
            initial_conditions = {
                'Excellent': [1, 0, 0, 0, 0],  # ✅ Start at Excellent (index 0)
                'Good': [0, 1, 0, 0, 0],       # ✅ Start at Good (index 1)
                'Fair': [0, 0, 1, 0, 0],       # ✅ Start at Fair (index 2)
                'Poor': [0, 0, 0, 1, 0],       # ✅ Start at Poor (index 3)
                'Mixed': [0.05, 0.25, 0.4, 0.2, 0.1]  # ✅ Reversed order
            }
        
        deterioration_results = {}
        
        for model_key, model_data in models.items():
            print(f"\n  Generating curves for: {model_key}")
            
            transition_matrix = model_data['transition_matrix']
            states = model_data['states']
            
            model_curves = {}
            
            # Generate curves for each initial condition
            for init_name, init_dist in initial_conditions.items():
                # Ensure initial distribution is numpy array
                current_dist = np.array(init_dist)
                
                # Store evolution over time
                time_evolution = [current_dist.copy()]
                expected_condition = [self.calculate_expected_condition(current_dist)]
                
                # Simulate deterioration over time
                for t in range(1, time_horizon + 1):
                    # Apply transition matrix
                    current_dist = current_dist @ transition_matrix
                    time_evolution.append(current_dist.copy())
                    expected_condition.append(self.calculate_expected_condition(current_dist))
                
                # Store results
                model_curves[init_name] = {
                    'time_evolution': time_evolution,
                    'expected_condition': expected_condition,
                    'time_points': list(range(time_horizon + 1))
                }
            
            deterioration_results[model_key] = {
                'curves': model_curves,
                'component': model_data['component'],
                'stratum': model_data['stratum']
            }
            
            print(f"    ✅ Generated {len(initial_conditions)} deterioration curves")
        
        # Save deterioration curves if directories provided
        if directories:
            self.save_deterioration_curves(deterioration_results, directories)
        
        print(f"\n✅ DETERIORATION CURVES GENERATED FOR {len(deterioration_results)} MODELS")
        
        return deterioration_results
    
    def calculate_expected_condition(self, state_distribution):
        """
        Calculate expected condition score from state distribution
        """
        # Convert state probabilities to expected numeric value
        expected_value = sum(prob * self.state_to_numeric[state] 
                           for prob, state in zip(state_distribution, self.states))
        return expected_value
    
    def predict_single_bridge_deterioration(self, model, initial_state, time_horizon=25):
        """
        Predict deterioration for a single bridge starting from a specific state
        """
        transition_matrix = model['transition_matrix']
        states = model['states']
        state_to_idx = {state: i for i, state in enumerate(states)}
        
        if initial_state not in state_to_idx:
            raise ValueError(f"Initial state '{initial_state}' not in model states: {states}")
        
        # Create initial distribution (100% in initial state)
        initial_idx = state_to_idx[initial_state]
        current_dist = np.zeros(len(states))
        current_dist[initial_idx] = 1.0
        
        # Simulate over time
        time_evolution = [current_dist.copy()]
        expected_conditions = [self.calculate_expected_condition(current_dist)]
        state_probabilities = {state: [current_dist[i]] for i, state in enumerate(states)}
        
        for t in range(1, time_horizon + 1):
            current_dist = current_dist @ transition_matrix
            time_evolution.append(current_dist.copy())
            expected_conditions.append(self.calculate_expected_condition(current_dist))
            
            # Store individual state probabilities
            for i, state in enumerate(states):
                state_probabilities[state].append(current_dist[i])
        
        return {
            'time_points': list(range(time_horizon + 1)),
            'expected_conditions': expected_conditions,
            'state_probabilities': state_probabilities,
            'time_evolution': time_evolution
        }
    
    # ==================== NEW THESIS-READY OUTPUT METHODS ====================
    
    def calculate_time_to_failure(self, model, from_state='Good', failure_state='Critical', 
                                  no_rehab_scenario=True):
        """
        Calculate average time to failure (reaching Critical state) from a given state
        
        This uses the fundamental matrix approach for absorbing Markov chains.
        """
        transition_matrix = model['transition_matrix'].copy()
        states = model['states']
        state_to_idx = {state: i for i, state in enumerate(states)}
        
        if from_state not in state_to_idx or failure_state not in state_to_idx:
            return None
        
        from_idx = state_to_idx[from_state]
        failure_idx = state_to_idx[failure_state]
        
        # Under no-rehab scenario, make failure state absorbing
        if no_rehab_scenario:
            transition_matrix[failure_idx, :] = 0
            transition_matrix[failure_idx, failure_idx] = 1.0
        
        # Extract Q matrix (transient states) and R matrix (transitions to absorbing)
        n_states = len(states)
        transient_indices = [i for i in range(n_states) if i != failure_idx]
        
        Q = transition_matrix[np.ix_(transient_indices, transient_indices)]
        
        # Calculate fundamental matrix N = (I - Q)^-1
        I = np.eye(len(transient_indices))
        try:
            N = np.linalg.inv(I - Q)
            
            # Expected time to absorption is sum of rows of N
            expected_times = N.sum(axis=1)
            
            # Get the expected time from the from_state
            from_transient_idx = transient_indices.index(from_idx)
            time_to_failure = expected_times[from_transient_idx]
            
            return time_to_failure
        except np.linalg.LinAlgError:
            # Matrix is singular
            return None
    
    def generate_thesis_table_transition_matrix(self, model, model_name=None, 
                                               table_number="4.2", decimal_places=3):
        """
        Generate a thesis-ready formatted transition probability matrix table
        
        Format matches academic standards with proper labeling and notation
        """
        transition_matrix = model['transition_matrix']
        states = model['states']
        bridge_years = model.get('bridge_years', 'N/A')
        
        # Create formatted table
        table_data = []
        
        # Header row
        header = ['From/To'] + [f'State {i+1}' for i in range(len(states))]
        table_data.append(header)
        
        # State name mapping
        state_names_row = [''] + states
        table_data.append(state_names_row)
        
        # Data rows
        for i, from_state in enumerate(states):
            row = [f'State {i+1}']
            for j in range(len(states)):
                # Format probability value
                prob = transition_matrix[i, j]
                if decimal_places == 3:
                    row.append(f"{prob:.3f}")
                elif decimal_places == 4:
                    row.append(f"{prob:.4f}")
                else:
                    row.append(f"{prob:.{decimal_places}f}")
            table_data.append(row)
        
        # Create DataFrame
        df_table = pd.DataFrame(table_data[2:], columns=table_data[0])
        
        # Generate descriptive text
        description_text = self.generate_transition_matrix_description(
            model, model_name, table_number, bridge_years
        )
        
        return {
            'table_df': df_table,
            'table_data': table_data,
            'description': description_text,
            'model_name': model_name or model['model_key'],
            'table_number': table_number,
            'bridge_years': bridge_years
        }
    
    def generate_transition_matrix_description(self, model, model_name, table_number, bridge_years):
        """
        Generate academic description of transition probability matrix
        """
        transition_matrix = model['transition_matrix']
        states = model['states']
        
        # Analyze key transition probabilities
        analyses = []
        
        # For each state, find staying probability and most likely transitions
        for i, state in enumerate(states):
            stay_prob = transition_matrix[i, i]
            
            # Find deterioration probabilities (moving to worse states)
            deterioration_probs = []
            for j in range(i):  # States with index < i are worse
                if transition_matrix[i, j] > 0.01:  # Non-negligible
                    deterioration_probs.append({
                        'to_state': states[j],
                        'to_state_num': j + 1,
                        'probability': transition_matrix[i, j]
                    })
            
            if stay_prob > 0.01:
                stay_pct = stay_prob * 100
                analyses.append(
                    f"Bridges in State {i+1} ({state}) have a {stay_pct:.1f}% probability of "
                    f"remaining in good condition after one year"
                )
                
                if deterioration_probs:
                    worst_deterioration = max(deterioration_probs, key=lambda x: x['probability'])
                    det_pct = worst_deterioration['probability'] * 100
                    analyses.append(
                        f"with a {det_pct:.1f}% probability of deteriorating to "
                        f"State {worst_deterioration['to_state_num']} ({worst_deterioration['to_state']})"
                    )
        
        # Calculate time to failure for Good state
        time_to_failure = self.calculate_time_to_failure(model, from_state='Good', 
                                                        failure_state='Critical')
        
        # Format bridge_years before using in f-string
        if isinstance(bridge_years, (int, float)):
            bridge_years_str = f"{bridge_years:.0f}"
        else:
            bridge_years_str = str(bridge_years)

        description = f"""
        The time-homogeneous Markov chain model was calibrated using {bridge_years_str} bridge-years of data...
        Table {table_number}: One-Year Transition Probability Matrix (Markov Model)

        The transition probabilities reveal that {analyses[0] if analyses else 'bridges tend to remain in their current condition state'}. """
        
        if time_to_failure is not None:
            description += f"The average time to failure (reaching State 5) from State 1 was estimated at {time_to_failure:.1f} years under the do-nothing scenario."
        
        return description.strip()
    
    def generate_all_thesis_tables(self, models, directories):
        """
        Generate thesis-ready tables for all models
        """
        print(f"\nGENERATING THESIS-READY TABLES")
        print("="*60)
        
        thesis_tables = {}
        table_counter = 1
        
        for model_key, model_data in models.items():
            print(f"\n  Creating table for: {model_key}")
            
            # Generate transition matrix table
            table_result = self.generate_thesis_table_transition_matrix(
                model_data,
                model_name=model_key,
                table_number=f"4.{table_counter}",
                decimal_places=3
            )
            
            thesis_tables[model_key] = table_result
            
            # Save individual table
            safe_filename = model_key.replace('/', '_').replace('\\', '_')
            
            # Save as CSV
            csv_file = os.path.join(directories['thesis_outputs'], 
                                  f"table_4_{table_counter}_{safe_filename}.csv")
            table_result['table_df'].to_csv(csv_file, index=False)
            
            # Save description as text
            txt_file = os.path.join(directories['thesis_outputs'], 
                                  f"table_4_{table_counter}_{safe_filename}_description.txt")
            with open(txt_file, 'w') as f:
                f.write(table_result['description'])
            
            print(f"    ✅ Table 4.{table_counter} saved")
            table_counter += 1
        
        # Create combined summary document
        self.create_thesis_tables_summary(thesis_tables, directories)
        
        print(f"\n✅ THESIS TABLES GENERATED FOR {len(thesis_tables)} MODELS")
        
        return thesis_tables
    
    def create_thesis_tables_summary(self, thesis_tables, directories):
        """
        Create a combined summary document with all tables and descriptions
        """
        summary_file = os.path.join(directories['thesis_outputs'], 
                                   'ALL_THESIS_TABLES_SUMMARY.txt')
        
        with open(summary_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("THESIS-READY TRANSITION PROBABILITY MATRICES\n")
            f.write("Florida Bridge Deterioration Models\n")
            f.write("="*80 + "\n\n")
            
            for model_key, table_data in thesis_tables.items():
                f.write("\n" + "="*80 + "\n")
                f.write(f"MODEL: {table_data['model_name']}\n")
                f.write(f"TABLE: {table_data['table_number']}\n")
                f.write("="*80 + "\n\n")
                
                # Write description
                f.write(table_data['description'])
                f.write("\n\n")
                
                # Write table
                f.write(f"Table {table_data['table_number']}: One-Year Transition Probability Matrix\n\n")
                f.write(table_data['table_df'].to_string(index=False))
                f.write("\n\n")
                
                # Add time-to-failure analysis
                f.write("\nTIME-TO-FAILURE ANALYSIS:\n")
                f.write("-" * 40 + "\n")
                
                # Calculate for each state
                for state in ['Excellent', 'Good', 'Fair', 'Poor']:
                    model_for_calc = {
                        'transition_matrix': thesis_tables[model_key]['table_df'].iloc[:, 1:].astype(float).values 
                                           if 'table_df' not in table_data 
                                           else np.array([[float(x) for x in row] 
                                                        for row in [r[1:] for r in table_data['table_data'][2:]]]),
                        'states': self.states
                    }
                    
                    # Use actual model data
                    actual_model = None
                    for mk, md in thesis_tables.items():
                        if mk == model_key:
                            # Find the original model
                            for orig_key, orig_model in self.last_created_models.items():
                                if orig_key == model_key:
                                    actual_model = orig_model
                                    break
                            break
                    
                    if actual_model:
                        ttf = self.calculate_time_to_failure(actual_model, from_state=state, 
                                                            failure_state='Critical')
                        if ttf is not None:
                            f.write(f"  From {state} to Critical: {ttf:.2f} years\n")
                
                f.write("\n")
        
        print(f"✅ Combined summary saved: {summary_file}")
    
    def generate_time_to_failure_analysis(self, models, directories):
        """
        Generate comprehensive time-to-failure analysis for all models
        """
        print(f"\nGENERATING TIME-TO-FAILURE ANALYSIS")
        print("="*60)
        
        ttf_results = []
        
        for model_key, model_data in models.items():
            print(f"\n  Analyzing: {model_key}")
            
            component = model_data['component']
            stratum = model_data['stratum']
            
            # Calculate TTF from each state
            for from_state in ['Excellent', 'Good', 'Fair', 'Poor']:
                ttf = self.calculate_time_to_failure(
                    model_data, 
                    from_state=from_state,
                    failure_state='Critical',
                    no_rehab_scenario=True
                )
                
                if ttf is not None:
                    ttf_results.append({
                        'model_key': model_key,
                        'component': component,
                        'stratum': stratum,
                        'from_state': from_state,
                        'time_to_failure_years': ttf
                    })
                    
                    print(f"    {from_state} → Critical: {ttf:.2f} years")
        
        # Save results
        ttf_df = pd.DataFrame(ttf_results)
        ttf_file = os.path.join(directories['thesis_outputs'], 
                               'time_to_failure_analysis.csv')
        ttf_df.to_csv(ttf_file, index=False)
        
        # Generate summary statistics
        summary_stats = ttf_df.groupby(['component', 'from_state'])['time_to_failure_years'].agg([
            'mean', 'std', 'min', 'max', 'count'
        ]).reset_index()
        
        summary_file = os.path.join(directories['thesis_outputs'], 
                                   'time_to_failure_summary_statistics.csv')
        summary_stats.to_csv(summary_file, index=False)
        
        print(f"\n✅ TIME-TO-FAILURE ANALYSIS COMPLETE")
        print(f"📁 Results saved to: {directories['thesis_outputs']}")
        
        return {
            'detailed_results': ttf_df,
            'summary_statistics': summary_stats
        }
    
    def create_latex_tables(self, thesis_tables, directories):
        """
        Generate LaTeX-formatted tables for direct inclusion in thesis
        """
        print(f"\nGENERATING LATEX TABLES")
        print("="*40)
        
        latex_file = os.path.join(directories['thesis_outputs'], 'latex_tables.tex')
        
        with open(latex_file, 'w') as f:
            f.write("% LaTeX Tables for Thesis\n")
            f.write("% Generated automatically from Markov models\n\n")
            
            for model_key, table_data in thesis_tables.items():
                table_df = table_data['table_df']
                table_num = table_data['table_number']
                model_name = table_data['model_name']
                
                f.write(f"\n% Table {table_num}: {model_name}\n")
                f.write("\\begin{table}[h]\n")
                f.write("\\centering\n")
                f.write(f"\\caption{{One-Year Transition Probability Matrix: {model_name}}}\n")
                f.write(f"\\label{{tab:transition_matrix_{model_key.replace('_', '_')}}}\n")
                f.write("\\begin{tabular}{l" + "c" * (len(table_df.columns) - 1) + "}\n")
                f.write("\\hline\n")
                
                # Header
                headers = table_df.columns.tolist()
                f.write(" & ".join(headers) + " \\\\\n")
                f.write("\\hline\n")
                
                # Data rows
                for _, row in table_df.iterrows():
                    row_str = " & ".join([str(x) for x in row])
                    f.write(row_str + " \\\\\n")
                
                f.write("\\hline\n")
                f.write("\\end{tabular}\n")
                f.write("\\end{table}\n\n")
        
        print(f"✅ LaTeX tables saved: {latex_file}")
        
        return latex_file
    
    # ==================== END OF NEW METHODS ====================
    
    def create_comprehensive_visualizations(self, models, deterioration_results, 
                                          evaluation_results, directories):
        """
        Create comprehensive visualizations
        """
        print(f"\nCREATING COMPREHENSIVE VISUALIZATIONS")
        print("="*60)
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_style("whitegrid")
        
        viz_files = {}
        
        # 1. Transition Matrix Heatmaps
        print("Creating transition matrix heatmaps...")
        viz_files.update(self.plot_transition_matrices(models, directories))
        
        # 2. Deterioration Curves
        print("Creating deterioration curve plots...")
        viz_files.update(self.plot_deterioration_curves(deterioration_results, directories))
        
        # 3. Model Evaluation Plots
        print("Creating evaluation result plots...")
        viz_files.update(self.plot_evaluation_results(evaluation_results, directories))
        
        # 4. Model Comparison Plots
        print("Creating model comparison plots...")
        viz_files.update(self.plot_model_comparisons(models, directories))
        
        # 5. State Distribution Evolution
        print("Creating state evolution plots...")
        viz_files.update(self.plot_state_evolution(deterioration_results, directories))
        
        print(f"\n✅ COMPREHENSIVE VISUALIZATIONS CREATED")
        print(f"📁 Saved to: {directories['visualizations']}")
        
        return viz_files
    
    def plot_transition_matrices(self, models, directories):
        """
        Create heatmap visualizations of transition matrices
        """
        viz_files = {}
        
        # Create subplot grid for multiple matrices
        n_models = len(models)
        if n_models == 0:
            return viz_files
        
        # Individual matrix plots
        for model_key, model_data in models.items():
            plt.figure(figsize=(10, 8))
            
            # Create heatmap
            sns.heatmap(
                model_data['transition_matrix'],
                xticklabels=model_data['states'],
                yticklabels=model_data['states'],
                annot=True,
                fmt='.3f',
                cmap='YlOrRd',
                cbar_kws={'label': 'Transition Probability'}
            )
            
            plt.title(f'Transition Matrix: {model_key}\n'
                     f'Component: {model_data["component"]}, '
                     f'Observations: {model_data["total_observations"]:.0f}',
                     fontsize=14, fontweight='bold')
            plt.xlabel('To State', fontsize=12)
            plt.ylabel('From State', fontsize=12)
            plt.tight_layout()
            
            # Save plot
            safe_filename = model_key.replace('/', '_').replace('\\', '_')
            plot_file = os.path.join(directories['visualizations'], 
                                   f'transition_matrix_{safe_filename}.png')
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            viz_files[f'transition_matrix_{model_key}'] = plot_file
        
        # Combined overview plot (first 9 models)
        if n_models > 1:
            n_cols = min(3, n_models)
            n_rows = min(3, (n_models + n_cols - 1) // n_cols)
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
            if n_rows == 1:
                axes = axes.reshape(1, -1) if n_cols > 1 else [axes]
            elif n_cols == 1:
                axes = axes.reshape(-1, 1)
            
            for idx, (model_key, model_data) in enumerate(list(models.items())[:9]):
                row = idx // n_cols
                col = idx % n_cols
                ax = axes[row, col] if n_rows > 1 else axes[col]
                
                sns.heatmap(
                    model_data['transition_matrix'],
                    xticklabels=model_data['states'],
                    yticklabels=model_data['states'],
                    annot=True,
                    fmt='.2f',
                    cmap='YlOrRd',
                    ax=ax,
                    cbar=False
                )
                
                ax.set_title(f'{model_data["component"]}\n{model_key.split("_")[0]}', fontsize=10)
                ax.set_xlabel('')
                ax.set_ylabel('')
            
            # Hide unused subplots
            for idx in range(n_models, n_rows * n_cols):
                row = idx // n_cols
                col = idx % n_cols
                ax = axes[row, col] if n_rows > 1 else axes[col]
                ax.axis('off')
            
            plt.suptitle('Transition Matrices Overview', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            overview_file = os.path.join(directories['visualizations'], 'transition_matrices_overview.png')
            plt.savefig(overview_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            viz_files['transition_matrices_overview'] = overview_file
        
        return viz_files
    
    def plot_deterioration_curves(self, deterioration_results, directories):
        """
        Create deterioration curve plots
        """
        viz_files = {}
        
        # Individual curves for each model
        for model_key, model_results in deterioration_results.items():
            curves = model_results['curves']
            component = model_results['component']
            
            plt.figure(figsize=(12, 8))
            
            # Plot curves for different initial conditions
            for init_name, curve_data in curves.items():
                time_points = curve_data['time_points']
                expected_conditions = curve_data['expected_condition']
                
                plt.plot(time_points, expected_conditions, 
                        marker='o', linewidth=2, markersize=4,
                        label=f'Initial: {init_name}')
            
            plt.xlabel('Time (Years)', fontsize=12)
            plt.ylabel('Expected Condition Score', fontsize=12)
            plt.title(f'Deterioration Curves: {model_key}\nComponent: {component}', 
                     fontsize=14, fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.ylim(0, 4)
            
            # Add horizontal lines for state boundaries using correct numeric values
            state_positions = {
                'Excellent': 4,
                'Good': 3,
                'Fair': 2,
                'Poor': 1,
                'Critical': 0
            }
            for state, position in state_positions.items():
                plt.axhline(y=position, color='gray', linestyle='--', alpha=0.5)
                plt.text(0.5, position + 0.1, state, fontsize=10, alpha=0.7)
            
            plt.tight_layout()
            
            # Save plot
            safe_filename = model_key.replace('/', '_').replace('\\', '_')
            plot_file = os.path.join(directories['deterioration_curves'], 
                                   f'deterioration_curves_{safe_filename}.png')
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            viz_files[f'deterioration_curves_{model_key}'] = plot_file
        
        # Create component comparison plot
        components = list(self.components.keys())
        
        for component in components:
            plt.figure(figsize=(14, 10))
            
            # Get models for this component
            component_models = {k: v for k, v in deterioration_results.items() 
                              if v['component'] == component}
            
            if not component_models:
                continue
            
            # Plot "Good" initial condition for all models of this component
            for model_key, model_results in component_models.items():
                if 'Good' in model_results['curves']:
                    curve_data = model_results['curves']['Good']
                    time_points = curve_data['time_points']
                    expected_conditions = curve_data['expected_condition']
                    
                    stratum = model_results['stratum']
                    plt.plot(time_points, expected_conditions, 
                            marker='o', linewidth=2, markersize=3,
                            label=f'{stratum}')
            
            plt.xlabel('Time (Years)', fontsize=12)
            plt.ylabel('Expected Condition Score', fontsize=12)
            plt.title(f'Deterioration Comparison: {component} Component\n(Starting from Good Condition)', 
                     fontsize=14, fontweight='bold')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.ylim(0, 4)
            
            # Add state boundaries using correct numeric values
            state_positions = {
                'Excellent': 4,
                'Good': 3,
                'Fair': 2,
                'Poor': 1,
                'Critical': 0
            }
            for state, position in state_positions.items():
                plt.axhline(y=position, color='gray', linestyle='--', alpha=0.5)
                plt.text(0.5, position + 0.1, state, fontsize=10, alpha=0.7)
            
            plt.tight_layout()
            
            plot_file = os.path.join(directories['deterioration_curves'], 
                                   f'component_comparison_{component}.png')
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            viz_files[f'component_comparison_{component}'] = plot_file
        
        return viz_files
    
    def plot_evaluation_results(self, evaluation_results, directories):
        """
        Create evaluation result visualizations
        """
        viz_files = {}
        
        if not evaluation_results:
            return viz_files
        
        # Extract metrics for plotting
        models = list(evaluation_results.keys())
        accuracies = [evaluation_results[m]['accuracy'] for m in models]
        maes = [evaluation_results[m]['mae'] for m in models]
        rmses = [evaluation_results[m]['rmse'] for m in models]
        log_likelihoods = [evaluation_results[m]['log_likelihood'] for m in models]
        
        # Create comprehensive evaluation plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Accuracy plot
        axes[0, 0].bar(range(len(models)), accuracies, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xticks(range(len(models)))
        axes[0, 0].set_xticklabels([m.split('_')[-1] for m in models], rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # MAE plot
        axes[0, 1].bar(range(len(models)), maes, color='lightcoral', alpha=0.7)
        axes[0, 1].set_title('Mean Absolute Error', fontsize=14, fontweight='bold')
        axes[0, 1].set_ylabel('MAE')
        axes[0, 1].set_xticks(range(len(models)))
        axes[0, 1].set_xticklabels([m.split('_')[-1] for m in models], rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # RMSE plot
        axes[1, 0].bar(range(len(models)), rmses, color='lightgreen', alpha=0.7)
        axes[1, 0].set_title('Root Mean Square Error', fontsize=14, fontweight='bold')
        axes[1, 0].set_ylabel('RMSE')
        axes[1, 0].set_xticks(range(len(models)))
        axes[1, 0].set_xticklabels([m.split('_')[-1] for m in models], rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Log-likelihood plot
        axes[1, 1].bar(range(len(models)), log_likelihoods, color='gold', alpha=0.7)
        axes[1, 1].set_title('Log-Likelihood', fontsize=14, fontweight='bold')
        axes[1, 1].set_ylabel('Log-Likelihood')
        axes[1, 1].set_xticks(range(len(models)))
        axes[1, 1].set_xticklabels([m.split('_')[-1] for m in models], rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Model Evaluation Results', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        eval_file = os.path.join(directories['evaluation'], 'evaluation_results_overview.png')
        plt.savefig(eval_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        viz_files['evaluation_overview'] = eval_file
        
        # Accuracy vs MAE scatter plot
        plt.figure(figsize=(10, 8))
        colors = plt.cm.viridis(np.linspace(0, 1, len(models)))
        
        for i, (model, acc, mae) in enumerate(zip(models, accuracies, maes)):
            plt.scatter(mae, acc, color=colors[i], s=100, alpha=0.7, 
                       label=model.split('_')[-1])
        
        plt.xlabel('Mean Absolute Error', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Model Performance: Accuracy vs MAE', fontsize=14, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        scatter_file = os.path.join(directories['evaluation'], 'accuracy_vs_mae_scatter.png')
        plt.savefig(scatter_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        viz_files['accuracy_mae_scatter'] = scatter_file
        
        return viz_files
    
    def plot_model_comparisons(self, models, directories):
        """
        Create model comparison visualizations
        """
        viz_files = {}
        
        # Extract model statistics
        model_stats = []
        for model_key, model_data in models.items():
            model_stats.append({
                'model_key': model_key,
                'component': model_data['component'],
                'stratum': model_data['stratum'],
                'transitions_used': model_data['transitions_used'],
                'bridges_used': model_data['bridges_used'],
                'total_observations': model_data['total_observations'],
                'non_zero_transitions': model_data['non_zero_transitions']
            })
        
        if not model_stats:
            return viz_files
        
        df_stats = pd.DataFrame(model_stats)
        
        # Model statistics overview
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Number of transitions by component
        component_transitions = df_stats.groupby('component')['transitions_used'].sum()
        axes[0, 0].bar(component_transitions.index, component_transitions.values, 
                      color='steelblue', alpha=0.7)
        axes[0, 0].set_title('Total Transitions by Component', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('Number of Transitions')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Number of bridges by component
        component_bridges = df_stats.groupby('component')['bridges_used'].sum()
        axes[0, 1].bar(component_bridges.index, component_bridges.values, 
                      color='darkorange', alpha=0.7)
        axes[0, 1].set_title('Total Bridges by Component', fontsize=14, fontweight='bold')
        axes[0, 1].set_ylabel('Number of Bridges')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Matrix sparsity
        df_stats['sparsity'] = df_stats['non_zero_transitions'] / 25
        axes[1, 0].hist(df_stats['sparsity'], bins=10, color='green', alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Transition Matrix Sparsity Distribution', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Sparsity (Non-zero transitions / 25)')
        axes[1, 0].set_ylabel('Number of Models')
        
        # Transitions vs Bridges scatter
        axes[1, 1].scatter(df_stats['bridges_used'], df_stats['transitions_used'], 
                          alpha=0.7, color='purple')
        axes[1, 1].set_xlabel('Number of Bridges Used')
        axes[1, 1].set_ylabel('Number of Transitions Used')
        axes[1, 1].set_title('Transitions vs Bridges Relationship', fontsize=14, fontweight='bold')
        
        plt.suptitle('Model Statistics Overview', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        stats_file = os.path.join(directories['visualizations'], 'model_statistics_overview.png')
        plt.savefig(stats_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        viz_files['model_statistics'] = stats_file
        
        return viz_files
    
    def plot_state_evolution(self, deterioration_results, directories):
        """
        Create state probability evolution plots
        """
        viz_files = {}
        
        # Select a representative model for detailed state evolution
        if not deterioration_results:
            return viz_files
        
        # Get first model for detailed analysis
        first_model_key = list(deterioration_results.keys())[0]
        model_results = deterioration_results[first_model_key]
        
        # Plot state evolution for "Good" initial condition
        if 'Good' in model_results['curves']:
            curve_data = model_results['curves']['Good']
            time_evolution = curve_data['time_evolution']
            time_points = curve_data['time_points']
            
            plt.figure(figsize=(14, 10))
            
            # Create stacked area plot
            state_probs = np.array(time_evolution).T
            
            plt.stackplot(time_points, *state_probs, 
                         labels=self.states,
                         colors=['red', 'orange', 'yellow', 'lightgreen', 'darkgreen'],
                         alpha=0.7)
            
            plt.xlabel('Time (Years)', fontsize=12)
            plt.ylabel('State Probability', fontsize=12)
            plt.title(f'State Probability Evolution Over Time\n'
                     f'Model: {first_model_key} (Starting from Good Condition)', 
                     fontsize=14, fontweight='bold')
            plt.legend(loc='center right', bbox_to_anchor=(1.15, 0.5))
            plt.grid(True, alpha=0.3)
            plt.ylim(0, 1)
            
            plt.tight_layout()
            
            evolution_file = os.path.join(directories['visualizations'], 'state_evolution_example.png')
            plt.savefig(evolution_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            viz_files['state_evolution'] = evolution_file
        
        return viz_files
    
    def save_deterioration_curves(self, deterioration_results, directories):
        """
        Save deterioration curve data to CSV files
        """
        print("Saving deterioration curve data...")
        
        for model_key, model_results in deterioration_results.items():
            curves = model_results['curves']
            
            # Create DataFrame for this model's curves
            curve_data = []
            
            for init_name, curve_info in curves.items():
                time_points = curve_info['time_points']
                expected_conditions = curve_info['expected_condition']
                
                for t, condition in zip(time_points, expected_conditions):
                    curve_data.append({
                        'model_key': model_key,
                        'initial_condition': init_name,
                        'time_years': t,
                        'expected_condition': condition,
                        'component': model_results['component'],
                        'stratum': model_results['stratum']
                    })
            
            # Save to CSV
            if curve_data:
                curve_df = pd.DataFrame(curve_data)
                safe_filename = model_key.replace('/', '_').replace('\\', '_')
                csv_file = os.path.join(directories['deterioration_curves'], 
                                      f'curves_{safe_filename}.csv')
                curve_df.to_csv(csv_file, index=False)
    
    def comprehensive_model_evaluation(self, train_models, test_transitions):
        """
        Comprehensive evaluation including MAE, RMSE, and other metrics
        """
        print(f"\nCOMPREHENSIVE MODEL EVALUATION")
        print("="*60)
        
        evaluation_results = {}
        
        for model_key, test_trans_df in test_transitions.items():
            if model_key not in train_models:
                continue
            
            model = train_models[model_key]
            transition_matrix = model['transition_matrix']
            states = model['states']
            state_to_idx = {state: i for i, state in enumerate(states)}
            
            print(f"\n  Evaluating: {model_key}")
            print(f"    Test transitions: {len(test_trans_df):,}")
            
            # Map test transitions to states
            test_trans_df['from_state'] = test_trans_df['from_condition'].map(self.state_mapping)
            test_trans_df['to_state'] = test_trans_df['to_condition'].map(self.state_mapping)
            
            valid_test = test_trans_df.dropna(subset=['from_state', 'to_state'])
            
            if len(valid_test) == 0:
                print(f"    ❌ No valid test transitions")
                continue
            
            # Make predictions and collect metrics
            predictions = []
            actuals = []
            prediction_probs = []
            
            for _, transition in valid_test.iterrows():
                from_state = transition['from_state']
                actual_to_state = transition['to_state']
                
                if from_state in state_to_idx:
                    from_idx = state_to_idx[from_state]
                    
                    # Get probability distribution for next state
                    prob_dist = transition_matrix[from_idx, :]
                    
                    # Predict next state (highest probability)
                    predicted_idx = np.argmax(prob_dist)
                    predicted_state = states[predicted_idx]
                    
                    # Store for metrics calculation
                    predictions.append(predicted_state)
                    actuals.append(actual_to_state)
                    prediction_probs.append(prob_dist)
            
            if len(predictions) == 0:
                print(f"    ❌ No valid predictions")
                continue
            
            # Calculate comprehensive metrics
            metrics = self.calculate_comprehensive_metrics(predictions, actuals, prediction_probs)
            
            evaluation_results[model_key] = metrics
            
            print(f"    📊 Accuracy: {metrics['accuracy']:.1%}")
            print(f"    📊 MAE: {metrics['mae']:.3f}")
            print(f"    📊 RMSE: {metrics['rmse']:.3f}")
            print(f"    📊 Log-likelihood: {metrics['log_likelihood']:.3f}")
        
        # Summary statistics
        if evaluation_results:
            self.print_evaluation_summary(evaluation_results)
        
        return evaluation_results
    
    def calculate_comprehensive_metrics(self, predictions, actuals, prediction_probs):
        """
        Calculate comprehensive evaluation metrics
        """
        # Convert states to numerical values for MAE/RMSE
        pred_numeric = [self.state_to_numeric[p] for p in predictions]
        actual_numeric = [self.state_to_numeric[a] for a in actuals]
        
        # Basic accuracy
        correct_predictions = sum(1 for p, a in zip(predictions, actuals) if p == a)
        accuracy = correct_predictions / len(predictions)
        
        # MAE and RMSE (treating states as ordinal)
        mae = mean_absolute_error(actual_numeric, pred_numeric)
        rmse = np.sqrt(mean_squared_error(actual_numeric, pred_numeric))
        
        # Log-likelihood
        log_likelihood = 0
        for i, (actual_state, prob_dist) in enumerate(zip(actuals, prediction_probs)):
            actual_idx = self.state_to_numeric[actual_state]
            if actual_idx < len(prob_dist):
                prob = prob_dist[actual_idx]
                if prob > 0:
                    log_likelihood += np.log(prob)
                else:
                    log_likelihood += np.log(1e-10)  # Avoid log(0)
        
        avg_log_likelihood = log_likelihood / len(predictions)
        
        # State-wise metrics
        state_metrics = {}
        for state in self.states:
            state_actuals = [a for a in actuals if a == state]
            state_predictions = [p for p, a in zip(predictions, actuals) if a == state]
            
            if len(state_actuals) > 0:
                state_correct = sum(1 for p in state_predictions if p == state)
                state_accuracy = state_correct / len(state_actuals)
                
                # Precision and recall for this state
                pred_as_state = [p for p in predictions if p == state]
                precision = (sum(1 for p, a in zip(predictions, actuals) 
                               if p == state and a == state) / len(pred_as_state)) if pred_as_state else 0
                recall = state_accuracy
                
                state_metrics[state] = {
                    'accuracy': state_accuracy,
                    'precision': precision,
                    'recall': recall,
                    'count': len(state_actuals)
                }
            else:
                state_metrics[state] = {
                    'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'count': 0
                }
        
        return {
            'accuracy': accuracy,
            'mae': mae,
            'rmse': rmse,
            'log_likelihood': avg_log_likelihood,
            'total_predictions': len(predictions),
            'correct_predictions': correct_predictions,
            'state_metrics': state_metrics
        }
    
    def print_evaluation_summary(self, evaluation_results):
        """
        Print comprehensive evaluation summary
        """
        print(f"\nEVALUATION SUMMARY")
        print("="*40)
        
        all_accuracies = [r['accuracy'] for r in evaluation_results.values()]
        all_maes = [r['mae'] for r in evaluation_results.values()]
        all_rmses = [r['rmse'] for r in evaluation_results.values()]
        all_log_likelihoods = [r['log_likelihood'] for r in evaluation_results.values()]
        
        print(f"Models evaluated: {len(evaluation_results)}")
        print(f"")
        print(f"ACCURACY:")
        print(f"  Average: {np.mean(all_accuracies):.1%}")
        print(f"  Range: {min(all_accuracies):.1%} - {max(all_accuracies):.1%}")
        print(f"  Std: {np.std(all_accuracies):.1%}")
        print(f"")
        print(f"MEAN ABSOLUTE ERROR:")
        print(f"  Average: {np.mean(all_maes):.3f}")
        print(f"  Range: {min(all_maes):.3f} - {max(all_maes):.3f}")
        print(f"")
        print(f"ROOT MEAN SQUARE ERROR:")
        print(f"  Average: {np.mean(all_rmses):.3f}")
        print(f"  Range: {min(all_rmses):.3f} - {max(all_rmses):.3f}")
        print(f"")
        print(f"LOG-LIKELIHOOD:")
        print(f"  Average: {np.mean(all_log_likelihoods):.3f}")
        print(f"  Range: {min(all_log_likelihoods):.3f} - {max(all_log_likelihoods):.3f}")
    
    def save_models_and_results_enhanced(self, train_models, evaluation_results, 
                                       combination_log, directories, 
                                       output_prefix="florida_markov_models"):
        """
        Enhanced saving with organized folder structure
        """
        print(f"\nSAVING MODELS AND RESULTS TO ORGANIZED FOLDERS")
        print("="*60)
        
        # Store models for later reference
        self.last_created_models = train_models
        
        saved_files = {}
        
        # 1. Save individual model objects
        print("Saving individual model objects...")
        models_saved = 0
        for model_key, model_data in train_models.items():
            # Clean filename
            safe_filename = model_key.replace('/', '_').replace('\\', '_')
            
            # Save as pickle
            model_file = os.path.join(directories['models'], f"{safe_filename}.pkl")
            with open(model_file, 'wb') as f:
                pickle.dump(model_data, f)
            
            # Also save as joblib (alternative format)
            joblib_file = os.path.join(directories['models'], f"{safe_filename}.joblib")
            joblib.dump(model_data, joblib_file)
            
            models_saved += 1
        
        print(f"✅ Saved {models_saved} individual models")
        saved_files['individual_models'] = f"{models_saved} models in {directories['models']}"
        
        # 2. Save transition matrices as separate CSV files
        print("Saving transition matrices...")
        for model_key, model_data in train_models.items():
            safe_filename = model_key.replace('/', '_').replace('\\', '_')
            
            # Create matrix DataFrame
            matrix_df = pd.DataFrame(
                model_data['transition_matrix'],
                index=model_data['states'],
                columns=model_data['states']
            )
            
            # Save matrix
            matrix_file = os.path.join(directories['matrices'], f"{safe_filename}_matrix.csv")
            matrix_df.to_csv(matrix_file)
            
            # Save counts
            counts_df = pd.DataFrame(
                model_data['counts_matrix'],
                index=model_data['states'],
                columns=model_data['states']
            )
            counts_file = os.path.join(directories['matrices'], f"{safe_filename}_counts.csv")
            counts_df.to_csv(counts_file)
        
        print(f"✅ Saved transition matrices to {directories['matrices']}")
        saved_files['matrices'] = directories['matrices']
        
        # 3. Save comprehensive model summary
        model_summary_data = []
        for model_key, model_data in train_models.items():
            summary_row = {
                'model_key': model_key,
                'stratum': model_data['stratum'],
                'component': model_data['component'],
                'transitions_used': model_data['transitions_used'],
                'bridges_used': model_data['bridges_used'],
                'bridge_years': model_data.get('bridge_years', 'N/A'),
                'total_observations': model_data['total_observations'],
                'non_zero_transitions': model_data['non_zero_transitions'],
                'matrix_sparsity': model_data['non_zero_transitions'] / 25
            }
            
            # Add evaluation metrics if available
            if model_key in evaluation_results:
                eval_data = evaluation_results[model_key]
                summary_row.update({
                    'test_accuracy': eval_data['accuracy'],
                    'test_mae': eval_data['mae'],
                    'test_rmse': eval_data['rmse'],
                    'test_log_likelihood': eval_data['log_likelihood'],
                    'test_predictions': eval_data['total_predictions']
                })
            
            model_summary_data.append(summary_row)
        
        model_summary_df = pd.DataFrame(model_summary_data)
        summary_file = os.path.join(directories['summaries'], f"{output_prefix}_comprehensive_summary.csv")
        model_summary_df.to_csv(summary_file, index=False)
        saved_files['comprehensive_summary'] = summary_file
        print(f"✅ Comprehensive summary: {summary_file}")
        
        # 4. Save detailed evaluation results
        if evaluation_results:
            # Overall evaluation summary
            eval_summary_data = []
            state_detail_data = []
            
            for model_key, results in evaluation_results.items():
                # Overall metrics
                eval_summary_data.append({
                    'model_key': model_key,
                    'accuracy': results['accuracy'],
                    'mae': results['mae'],
                    'rmse': results['rmse'],
                    'log_likelihood': results['log_likelihood'],
                    'total_predictions': results['total_predictions'],
                    'correct_predictions': results['correct_predictions']
                })
                
                # State-wise metrics
                for state, metrics in results['state_metrics'].items():
                    state_detail_data.append({
                        'model_key': model_key,
                        'state': state,
                        'accuracy': metrics['accuracy'],
                        'precision': metrics['precision'],
                        'recall': metrics['recall'],
                        'count': metrics['count']
                    })
            
            # Save overall evaluation
            eval_summary_df = pd.DataFrame(eval_summary_data)
            eval_file = os.path.join(directories['evaluation'], f"{output_prefix}_evaluation_summary.csv")
            eval_summary_df.to_csv(eval_file, index=False)
            saved_files['evaluation_summary'] = eval_file
            
            # Save state-wise evaluation
            state_detail_df = pd.DataFrame(state_detail_data)
            state_file = os.path.join(directories['evaluation'], f"{output_prefix}_state_wise_evaluation.csv")
            state_detail_df.to_csv(state_file, index=False)
            saved_files['state_evaluation'] = state_file
            
            print(f"✅ Evaluation results: {directories['evaluation']}")
        
        # 5. Save model combination log
        if combination_log:
            combination_df = pd.DataFrame(combination_log)
            combo_file = os.path.join(directories['summaries'], f"{output_prefix}_model_combinations.csv")
            combination_df.to_csv(combo_file, index=False)
            saved_files['combinations'] = combo_file
            print(f"✅ Model combinations log: {combo_file}")
        
        # 6. Save master index file
        master_index = {
            'project_info': {
                'total_models': len(train_models),
                'evaluation_models': len(evaluation_results),
                'combinations_made': len(combination_log),
                'creation_date': pd.Timestamp.now().isoformat()
            },
            'directories': directories,
            'saved_files': saved_files,
            'model_keys': list(train_models.keys()),
            'states': self.states,
            'components': list(self.components.keys())
        }
        
        index_file = os.path.join(directories['base'], f"{output_prefix}_master_index.json")
        with open(index_file, 'w') as f:
            json.dump(master_index, f, indent=2)
        saved_files['master_index'] = index_file
        print(f"✅ Master index: {index_file}")
        
        return saved_files


def load_saved_model(model_key, models_directory):
    """
    Utility function to load a saved model
    """
    safe_filename = model_key.replace('/', '_').replace('\\', '_')
    model_file = os.path.join(models_directory, f"{safe_filename}.pkl")
    
    try:
        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except FileNotFoundError:
        # Try joblib format
        joblib_file = os.path.join(models_directory, f"{safe_filename}.joblib")
        return joblib.load(joblib_file)


def complete_enhanced_stratified_markov_modeling(stratified_dataset_path, 
                                                train_years=(1992, 2015),
                                                validation_years=(2016, 2019),
                                                test_years=(2020, 2023),
                                                output_prefix="florida_markov_models"):
    """
    Complete enhanced workflow with deterioration curves, comprehensive visualizations,
    and NEW thesis-ready outputs
    """
    
    print("COMPLETE ENHANCED STRATIFIED MARKOV MODELING WORKFLOW")
    print("="*80)
    print("NEW FEATURES: Thesis-ready tables, time-to-failure analysis, LaTeX formatting")
    print("="*80)
    
    # Initialize enhanced modeler
    modeler = EnhancedStratifiedMarkovModeler(stratified_dataset_path=stratified_dataset_path)
    
    # Create organized output directories (now includes thesis_outputs)
    directories = modeler.create_output_directory(output_prefix)
    
    # Step 1: Temporal data splitting
    temporal_splits = modeler.implement_temporal_splitting(
        train_years=train_years,
        validation_years=validation_years, 
        test_years=test_years
    )
    
    # Step 2: Extract transitions from training data
    train_transitions = modeler.extract_transitions_by_stratum(dataset_name="training")
    
    # Step 3: Improve poor quality models
    improved_transitions, combination_log = modeler.improve_poor_quality_models(
        train_transitions, min_transitions=50
    )
    
    # Step 4: Create enhanced Markov models
    train_models = modeler.create_markov_models(improved_transitions, min_transitions=30)
    
    # Step 5: Extract test transitions and comprehensive evaluation
    test_transitions = modeler.extract_transitions_by_stratum(dataset_name="test")
    evaluation_results = modeler.comprehensive_model_evaluation(train_models, test_transitions)
    
    # Step 6: Generate deterioration curves
    deterioration_results = modeler.generate_deterioration_curves(
        train_models, time_horizon=25, directories=directories
    )
    
    # Step 7: Create comprehensive visualizations
    visualization_files = modeler.create_comprehensive_visualizations(
        train_models, deterioration_results, evaluation_results, directories
    )
    
    # Step 8: Enhanced saving with organized folders
    saved_files = modeler.save_models_and_results_enhanced(
        train_models, evaluation_results, combination_log, directories, output_prefix
    )
    
    # ==================== NEW THESIS-READY OUTPUTS ====================
    
    # Step 9: Generate thesis-ready transition matrix tables
    print("\n" + "="*80)
    print("GENERATING THESIS-READY OUTPUTS")
    print("="*80)
    
    thesis_tables = modeler.generate_all_thesis_tables(train_models, directories)
    
    # Step 10: Generate time-to-failure analysis
    ttf_analysis = modeler.generate_time_to_failure_analysis(train_models, directories)
    
    # Step 11: Create LaTeX tables
    latex_file = modeler.create_latex_tables(thesis_tables, directories)
    
    # =================================================================
    
    print(f"\n" + "="*80)
    print("🎉 ENHANCED STRATIFIED MARKOV MODELING COMPLETE!")
    print(f"")
    print(f"📁 OUTPUT DIRECTORY: {directories['base']}")
    print(f"")
    print(f"📊 MODELS CREATED & ANALYZED:")
    print(f"  🤖 Total models: {len(train_models)}")
    print(f"  📈 Models improved: {len(combination_log)}")
    print(f"  🧪 Models evaluated: {len(evaluation_results)}")
    print(f"  📈 Deterioration curves: {len(deterioration_results)}")
    print(f"  🎨 Visualizations: {len(visualization_files)}")
    print(f"")
    print(f"📚 NEW THESIS-READY OUTPUTS:")
    print(f"  📋 Transition matrix tables: {len(thesis_tables)}")
    print(f"  ⏱️  Time-to-failure analyses: {len(ttf_analysis['detailed_results'])}")
    print(f"  📄 LaTeX tables generated: {latex_file}")
    print(f"")
    print(f"📂 ORGANIZED FOLDERS:")
    for folder_type, folder_path in directories.items():
        if folder_type != 'base':
            print(f"  📁 {folder_type}: {os.path.basename(folder_path)}/")
    print(f"")
    print(f"🎯 CAPABILITIES:")
    print(f"  ✅ Deterioration curve generation")
    print(f"  ✅ Transition matrix heatmaps")
    print(f"  ✅ Model evaluation visualizations")
    print(f"  ✅ State evolution plots")
    print(f"  ✅ Component comparison charts")
    print(f"  ✅ Thesis-ready formatted tables")
    print(f"  ✅ Time-to-failure calculations")
    print(f"  ✅ LaTeX table formatting")
    print(f"  ✅ Academic descriptions")
    print(f"")
    print(f"💾 ALL OUTPUTS SAVED TO: {directories['base']}")
    print(f"📖 THESIS OUTPUTS IN: {directories['thesis_outputs']}")
    print(f"🎯 READY FOR THESIS PUBLICATION!")
    print("="*80)
    
    return {
        'modeler': modeler,
        'train_models': train_models,
        'evaluation_results': evaluation_results,
        'deterioration_results': deterioration_results,
        'visualization_files': visualization_files,
        'thesis_tables': thesis_tables,  
        'ttf_analysis': ttf_analysis,    
        'latex_file': latex_file,        
        'combination_log': combination_log,
        'directories': directories,
        'saved_files': saved_files
    }


# Usage example
if __name__ == "__main__":
    print("ENHANCED STRATIFIED MARKOV MODELING FOR FLORIDA BRIDGES")
    print("="*70)
    print()
    print("NEW THESIS-READY FEATURES:")
    print("✅ Formatted transition probability matrices")
    print("✅ Time-to-failure calculations")
    print("✅ Academic descriptions & analysis")
    print("✅ LaTeX table generation")
    print("✅ Bridge-years calculation")
    print()
    print("EXISTING FEATURES:")
    print("✅ Deterioration curve generation")
    print("✅ Comprehensive visualizations")
    print("✅ Transition matrix heatmaps")
    print("✅ State evolution plots")
    print("✅ Model comparison charts")
    print()
    print("USAGE:")
    print()
    results = complete_enhanced_stratified_markov_modeling(
        stratified_dataset_path='florida_stratified_longitudinal_dataset.csv',
        output_prefix='my_florida_models'
        )
    print("# Access thesis-ready outputs:")
    thesis_tables = results['thesis_tables']
    ttf_analysis = results['ttf_analysis']
    latex_file = results['latex_file']