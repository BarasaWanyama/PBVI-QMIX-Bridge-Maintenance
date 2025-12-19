import pandas as pd
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path

class FloridaBridgeStratifier:
    """
    Strategic stratification implementation for Florida concrete bridge longitudinal data
    Adapted from comprehensive NBI stratification approach for pre-processed data
    Enhanced with thesis-quality report generation
    """
    
    def __init__(self, longitudinal_data_path=None, longitudinal_df=None):
        """
        Initialize with either file path or DataFrame
        
        Parameters:
        -----------
        longitudinal_data_path : str
            Path to the processed longitudinal CSV file
        longitudinal_df : pd.DataFrame
            Pre-loaded longitudinal DataFrame
        """
        if longitudinal_df is not None:
            self.df = longitudinal_df.copy()
        elif longitudinal_data_path is not None:
            self.df = pd.read_csv(longitudinal_data_path)
        else:
            raise ValueError("Must provide either longitudinal_data_path or longitudinal_df")
        
        # Setup logging
        logging.basicConfig(level=logging.INFO, format='%(message)s')
        self.logger = logging.getLogger(__name__)
        
        # Initialize storage for report data
        self.report_data = {}
        
        print("FLORIDA CONCRETE BRIDGE STRATEGIC STRATIFICATION")
        print("="*70)
    
    def verify_condition_columns(self):
        """Verify that individual condition rating columns are preserved"""
        print(f"\nCOLUMN VERIFICATION:")
        print("="*30)
        
        required_columns = ['deck_cond', 'superstructure_cond', 'substructure_cond', 'condition_rating']
        
        print(f"Dataset columns check:")
        for col in required_columns:
            if col in self.df.columns:
                non_null_count = self.df[col].notna().sum()
                print(f"  ✅ {col}: {non_null_count:,} non-null values")
            else:
                print(f"  ❌ {col}: MISSING")
    
    def assess_longitudinal_data_size(self):
        # Verify condition columns are present
        self.verify_condition_columns()
        """
        Step 1: Comprehensive assessment of the longitudinal data
        """
        print("\nSTEP 1: LONGITUDINAL DATA SIZE ASSESSMENT")
        print("="*50)
        
        total_records = len(self.df)
        unique_bridges = self.df['structure_number'].nunique()
        
        # Inspection frequency analysis
        inspections_per_bridge = self.df.groupby('structure_number').size()
        
        print(f"DATASET OVERVIEW:")
        print(f"  Total inspection records: {total_records:,}")
        print(f"  Unique bridges: {unique_bridges:,}")
        print(f"  Average inspections per bridge: {inspections_per_bridge.mean():.1f}")
        print(f"  Min inspections per bridge: {inspections_per_bridge.min()}")
        print(f"  Max inspections per bridge: {inspections_per_bridge.max()}")
        
        # Store for report
        self.report_data['dataset_overview'] = {
            'total_records': total_records,
            'unique_bridges': unique_bridges,
            'avg_inspections': inspections_per_bridge.mean(),
            'min_inspections': inspections_per_bridge.min(),
            'max_inspections': inspections_per_bridge.max()
        }
        
        # Year coverage
        yearly_counts = {}
        if 'inspection_year' in self.df.columns:
            year_range = self.df['inspection_year'].agg(['min', 'max'])
            yearly_counts = self.df['inspection_year'].value_counts().sort_index()
            
            print(f"\nTEMPORAL COVERAGE:")
            print(f"  Year range: {int(year_range['min'])} to {int(year_range['max'])}")
            print(f"  Total years: {len(yearly_counts)}")
            print(f"  Records per year:")
            for year, count in yearly_counts.items():
                bridges_that_year = self.df[self.df['inspection_year'] == year]['structure_number'].nunique()
                print(f"    {int(year)}: {count:,} records ({bridges_that_year:,} bridges)")
            
            self.report_data['temporal_coverage'] = {
                'year_min': int(year_range['min']),
                'year_max': int(year_range['max']),
                'yearly_counts': yearly_counts.to_dict()
            }
        
        # Bridge characteristics analysis
        bridge_level = self.df.groupby('structure_number').last().reset_index()
        
        if 'structure_kind' in bridge_level.columns:
            material_dist = bridge_level['structure_kind'].value_counts()
            print(f"\nMATERIAL DISTRIBUTION (Bridge Level):")
            for material_code, count in material_dist.items():
                print(f"  NBI Code {material_code}: {count:,} bridges")
            
            self.report_data['material_distribution'] = material_dist.to_dict()
        
        if 'year_built' in bridge_level.columns:
            year_built_clean = pd.to_numeric(bridge_level['year_built'], errors='coerce')
            year_stats = year_built_clean.describe()
            print(f"\nAGE DISTRIBUTION:")
            print(f"  Oldest bridge: {int(year_stats['min'])}")
            print(f"  Newest bridge: {int(year_stats['max'])}")
            print(f"  Average year built: {int(year_stats['mean'])}")
            print(f"  Median year built: {int(year_stats['50%'])}")
            
            self.report_data['age_distribution'] = {
                'min': int(year_stats['min']),
                'max': int(year_stats['max']),
                'mean': year_stats['mean'],
                'median': year_stats['50%']
            }
        
        # Condition rating overview
        condition_cols = ['deck_cond', 'superstructure_cond', 'substructure_cond', 'condition_rating']
        available_condition_cols = [col for col in condition_cols if col in self.df.columns]
        
        if available_condition_cols:
            print(f"\nCONDITION RATING OVERVIEW:")
            condition_distributions = {}
            for col in available_condition_cols:
                condition_dist = self.df[col].value_counts().sort_index()
                print(f"  {col.replace('_', ' ').title()}:")
                for rating, count in condition_dist.items():
                    if pd.notna(rating):
                        print(f"    Rating {int(rating)}: {count:,} records ({count/len(self.df)*100:.1f}%)")
                condition_distributions[col] = condition_dist.to_dict()
            
            self.report_data['condition_distributions'] = condition_distributions
        
        # Determine strategy based on size
        if unique_bridges > 8000:
            strategy = "SAMPLING_REQUIRED"
            target_sample = 4000
        elif unique_bridges > 3000:
            strategy = "SELECTIVE_SAMPLING" 
            target_sample = unique_bridges // 2
        else:
            strategy = "USE_ALL_DATA"
            target_sample = unique_bridges
        
        print(f"\nSTRATEGY RECOMMENDATION:")
        print(f"  Strategy: {strategy}")
        print(f"  Target bridge sample: {target_sample:,}")
        print(f"  Estimated final records: {target_sample * inspections_per_bridge.mean():.0f}")
        
        self.report_data['strategy'] = {
            'type': strategy,
            'target_sample': target_sample
        }
        
        return strategy, target_sample, yearly_counts
    
    def define_concrete_stratification_scheme(self):
        """
        Step 2: Define comprehensive stratification scheme for concrete bridges
        """
        print("\nSTEP 2: CONCRETE STRATIFICATION SCHEME")
        print("="*50)
        
        # Level 1: Material Type (Primary) - adapted for processed data
        material_strata = {
            'conventional': [1, 2],    # Regular concrete
            'prestressed': [5, 6],     # Prestressed concrete  
            'other_concrete': [3, 4]   # Other concrete types
        }
        
        # Level 2: Age Groups (Secondary)
        age_strata = {
            'old': (1900, 1980),      # Built before 1980 - legacy infrastructure
            'medium': (1980, 2000),   # Built 1980-2000 - modern design codes
            'new': (2000, 2025)       # Built after 2000 - current standards
        }
        
        # Level 3: Geographic Exposure (Tertiary) - Florida-specific
        def classify_florida_exposure(lat, lon):
            """
            Comprehensive Florida exposure classification based on coastal proximity
            """
            if pd.isna(lat) or pd.isna(lon):
                return 'unknown'
            
            try:
                lat = float(lat)
                lon = float(lon)
            except (ValueError, TypeError):
                return 'unknown'
            
            # High coastal exposure: Aggressive salt environment
            if (lon > -80.5 or  # Atlantic coast (very close)
                (lat < 26.0 and lon < -81.0) or  # Southwest Florida coast  
                lat < 25.0):  # Keys and extreme south
                return 'high_coastal'
            
            # Moderate coastal exposure: Some salt exposure
            elif (lon > -81.8 or  # Near Atlantic coast
                  (lat < 28.5 and lon < -82.5)):  # Near Gulf coast
                return 'moderate_coastal'
            
            # Inland: Minimal salt exposure
            else:
                return 'inland'
        
        print("MATERIAL STRATA:")
        for name, codes in material_strata.items():
            print(f"  {name}: NBI structure codes {codes}")
        
        print("\nAGE STRATA:")
        for name, (start, end) in age_strata.items():
            print(f"  {name}: Built {start}-{end}")
        
        print("\nFLORIDA EXPOSURE STRATA:")
        print("  high_coastal: Aggressive salt environment (≤5 miles from coast)")
        print("  moderate_coastal: Moderate salt exposure (5-20 miles from coast)")
        print("  inland: Minimal salt exposure (>20 miles from coast)")
        
        # Store stratification scheme
        self.report_data['stratification_scheme'] = {
            'material_strata': material_strata,
            'age_strata': age_strata,
            'exposure_definitions': {
                'high_coastal': 'Aggressive salt environment (≤5 miles from coast)',
                'moderate_coastal': 'Moderate salt exposure (5-20 miles from coast)',
                'inland': 'Minimal salt exposure (>20 miles from coast)'
            }
        }
        
        return material_strata, age_strata, classify_florida_exposure
    
    def apply_comprehensive_stratification(self, material_strata, age_strata, classify_exposure):
        """
        Step 3: Apply stratification comprehensively to bridge population
        """
        print("\nSTEP 3: APPLYING COMPREHENSIVE STRATIFICATION")
        print("="*50)
        
        # Work with bridge-level data for stratification
        bridge_level = self.df.sort_values(['structure_number', 'inspection_year']).groupby('structure_number').last().reset_index()
        
        print(f"Stratifying {len(bridge_level):,} unique bridges...")
        
        # Clean and prepare key stratification variables
        bridge_level['structure_kind_clean'] = pd.to_numeric(bridge_level['structure_kind'], errors='coerce')
        bridge_level['year_built_clean'] = pd.to_numeric(bridge_level['year_built'], errors='coerce')
        bridge_level['latitude_clean'] = pd.to_numeric(bridge_level.get('latitude', pd.Series([None]*len(bridge_level))), errors='coerce')
        bridge_level['longitude_clean'] = pd.to_numeric(bridge_level.get('longitude', pd.Series([None]*len(bridge_level))), errors='coerce')
        
        # Initialize stratification results
        strata_data = defaultdict(list)
        stratification_summary = defaultdict(int)
        
        # Apply stratification to each bridge
        for _, bridge in bridge_level.iterrows():
            
            # Determine material stratum
            material_type = 'unknown_material'
            structure_kind = bridge['structure_kind_clean']
            
            if pd.notna(structure_kind):
                for mat_name, codes in material_strata.items():
                    if structure_kind in codes:
                        material_type = mat_name
                        break
            
            # Determine age stratum
            age_type = 'unknown_age'
            year_built = bridge['year_built_clean']
            
            if pd.notna(year_built):
                for age_name, (start, end) in age_strata.items():
                    if start <= year_built < end:
                        age_type = age_name
                        break
            
            # Determine exposure stratum
            exposure_type = classify_exposure(
                bridge['latitude_clean'], 
                bridge['longitude_clean']
            )
            
            # Create comprehensive stratum key
            stratum_key = f"{material_type}_{age_type}_{exposure_type}"
            
            # Store bridge in appropriate stratum
            strata_data[stratum_key].append(bridge)
            stratification_summary[stratum_key] += 1
        
        # Create strata DataFrames
        strata_dfs = {}
        print(f"\nSTRATIFICATION RESULTS:")
        print(f"Created {len(strata_data)} potential strata:")
        
        for stratum_name, bridge_list in strata_data.items():
            if len(bridge_list) > 0:
                strata_dfs[stratum_name] = pd.DataFrame(bridge_list)
                print(f"  {stratum_name}: {len(bridge_list):,} bridges")
        
        # Store stratification results
        self.report_data['stratification_results'] = {
            stratum: len(df) for stratum, df in strata_dfs.items()
        }
        
        # Add stratum assignments to original longitudinal data
        bridge_stratum_map = {}
        for stratum_name, bridge_list in strata_data.items():
            for bridge_dict in bridge_list:
                bridge_stratum_map[bridge_dict['structure_number']] = stratum_name
        
        # Create assignment DataFrame
        strata_assignments = []
        for bridge_id, stratum in bridge_stratum_map.items():
            material, age, exposure = stratum.split('_', 2)
            strata_assignments.append({
                'structure_number': bridge_id,
                'stratum': stratum,
                'material_group': material,
                'age_group': age,
                'exposure_group': exposure
            })
        
        strata_df = pd.DataFrame(strata_assignments)
        self.df_with_strata = self.df.merge(strata_df, on='structure_number', how='left')
        
        return strata_dfs, strata_df
    
    def sample_within_strata(self, strata_dfs, target_total_bridges=4000, min_stratum_size=30):
        """
        Step 4: Intelligent sampling within each stratum
        """
        print(f"\nSTEP 4: INTELLIGENT SAMPLING WITHIN STRATA")
        print("="*50)
        
        total_bridges = sum(len(df) for df in strata_dfs.values())
        print(f"Total bridges before sampling: {total_bridges:,}")
        print(f"Target total bridges: {target_total_bridges:,}")
        
        # Remove strata that are too small for reliable analysis
        valid_strata = {name: df for name, df in strata_dfs.items() 
                       if len(df) >= min_stratum_size}
        
        removed_strata = {name: df for name, df in strata_dfs.items() 
                         if len(df) < min_stratum_size}
        
        if removed_strata:
            print(f"\nREMOVED {len(removed_strata)} STRATA WITH <{min_stratum_size} BRIDGES:")
            for name, df in removed_strata.items():
                print(f"  {name}: {len(df)} bridges (too small for reliable analysis)")
        
        print(f"\nVALID STRATA FOR ANALYSIS: {len(valid_strata)}")
        
        # Check if sampling is needed
        valid_total = sum(len(df) for df in valid_strata.values())
        if valid_total <= target_total_bridges:
            print(f"Dataset size ({valid_total:,}) is within target - using all valid bridges")
            self.report_data['sampling_summary'] = {
                'sampling_performed': False,
                'valid_strata_count': len(valid_strata),
                'total_bridges': valid_total
            }
            return valid_strata
        
        # Implement proportional allocation with constraints
        sampled_strata = {}
        total_sampled = 0
        sampling_details = []
        
        print(f"\nSAMPLING ALLOCATION (Proportional with constraints):")
        
        for stratum_name, stratum_df in valid_strata.items():
            stratum_size = len(stratum_df)
            
            # Calculate base proportional allocation
            proportion = stratum_size / valid_total
            base_allocation = int(proportion * target_total_bridges)
            
            # Apply sampling constraints
            min_sample = min(80, stratum_size)   # Minimum for statistical validity
            max_sample = min(600, stratum_size)  # Maximum to prevent dominance
            
            # Final allocation
            final_sample_size = max(min_sample, min(base_allocation, max_sample))
            
            # Perform sampling
            if final_sample_size >= stratum_size:
                sampled_strata[stratum_name] = stratum_df
                actual_sample = stratum_size
            else:
                sampled_strata[stratum_name] = stratum_df.sample(
                    n=final_sample_size, 
                    random_state=42
                )
                actual_sample = final_sample_size
            
            total_sampled += actual_sample
            sampling_rate = actual_sample / stratum_size
            
            print(f"  {stratum_name}:")
            print(f"    Original: {stratum_size:,} bridges")
            print(f"    Allocated: {base_allocation:,} (proportional)")
            print(f"    Final sample: {actual_sample:,} bridges")
            print(f"    Sampling rate: {sampling_rate:.1%}")
            
            sampling_details.append({
                'stratum': stratum_name,
                'original_size': stratum_size,
                'base_allocation': base_allocation,
                'final_sample': actual_sample,
                'sampling_rate': sampling_rate
            })
        
        print(f"\nSAMPLING SUMMARY:")
        print(f"  Total bridges sampled: {total_sampled:,}")
        print(f"  Overall sampling rate: {total_sampled/valid_total:.1%}")
        print(f"  Target achievement: {total_sampled/target_total_bridges:.1%}")
        
        # Store sampling summary
        self.report_data['sampling_summary'] = {
            'sampling_performed': True,
            'valid_strata_count': len(valid_strata),
            'total_original': valid_total,
            'total_sampled': total_sampled,
            'overall_rate': total_sampled/valid_total,
            'sampling_details': sampling_details
        }
        
        return sampled_strata
    
    def validate_sample_quality(self, original_strata, sampled_strata):
        """
        Step 5: Comprehensive sample quality validation
        """
        print(f"\nSTEP 5: COMPREHENSIVE SAMPLE QUALITY VALIDATION")
        print("="*50)
        
        validation_results = {}
        quality_scores = []
        
        print("STRATUM-BY-STRATUM VALIDATION:")
        
        for stratum_name in sampled_strata.keys():
            if stratum_name not in original_strata:
                continue
                
            original = original_strata[stratum_name]
            sample = sampled_strata[stratum_name]
            
            # Initialize validation metrics for this stratum
            stratum_checks = {}
            
            print(f"\n  {stratum_name}:")
            print(f"    Sample: {len(sample):,} / {len(original):,} bridges ({len(sample)/len(original):.1%})")
            
            # Check 1: Year built distribution
            if 'year_built_clean' in original.columns:
                orig_year = pd.to_numeric(original['year_built_clean'], errors='coerce').dropna()
                sample_year = pd.to_numeric(sample['year_built_clean'], errors='coerce').dropna()
                
                if len(orig_year) > 0 and len(sample_year) > 0:
                    year_diff = abs(orig_year.mean() - sample_year.mean())
                    stratum_checks['year_built_diff'] = year_diff
                    print(f"    Year built difference: {year_diff:.1f} years")
            
            # Check 2: Condition rating distributions
            condition_fields = ['deck_cond', 'superstructure_cond', 'substructure_cond', 'condition_rating']
            
            for cond_field in condition_fields:
                if cond_field in original.columns and cond_field in sample.columns:
                    orig_cond = pd.to_numeric(original[cond_field], errors='coerce').dropna()
                    sample_cond = pd.to_numeric(sample[cond_field], errors='coerce').dropna()
                    
                    if len(orig_cond) > 0 and len(sample_cond) > 0:
                        # Mean difference
                        mean_diff = abs(orig_cond.mean() - sample_cond.mean())
                        stratum_checks[f'{cond_field}_mean_diff'] = mean_diff
                        
                        # Distribution similarity (KS test approximation)
                        orig_dist = orig_cond.value_counts(normalize=True).sort_index()
                        sample_dist = sample_cond.value_counts(normalize=True).sort_index()
                        
                        # Calculate total variation distance
                        all_values = set(orig_dist.index) | set(sample_dist.index)
                        tv_distance = sum(abs(orig_dist.get(v, 0) - sample_dist.get(v, 0)) for v in all_values) / 2
                        
                        stratum_checks[f'{cond_field}_dist_diff'] = tv_distance
                        print(f"    {cond_field} mean diff: {mean_diff:.3f}, dist diff: {tv_distance:.3f}")
            
            # Calculate overall quality score for this stratum
            year_quality = 1.0 if stratum_checks.get('year_built_diff', 0) < 3 else 0.5
            condition_quality = np.mean([1.0 if stratum_checks.get(f'{cf}_mean_diff', 0) < 0.2 else 0.5 
                                       for cf in condition_fields 
                                       if f'{cf}_mean_diff' in stratum_checks])
            
            stratum_quality = (year_quality + condition_quality) / 2
            quality_scores.append(stratum_quality)
            stratum_checks['overall_quality'] = stratum_quality
            
            print(f"    Overall quality score: {stratum_quality:.2f}")
            
            validation_results[stratum_name] = stratum_checks
        
        # Overall quality assessment
        print(f"\nOVERALL QUALITY ASSESSMENT:")
        overall_quality = np.mean(quality_scores) if quality_scores else 0
        
        high_quality_strata = sum(1 for score in quality_scores if score >= 0.8)
        medium_quality_strata = sum(1 for score in quality_scores if 0.6 <= score < 0.8)
        low_quality_strata = sum(1 for score in quality_scores if score < 0.6)
        
        print(f"  High quality strata (≥0.8): {high_quality_strata}")
        print(f"  Medium quality strata (0.6-0.8): {medium_quality_strata}")
        print(f"  Low quality strata (<0.6): {low_quality_strata}")
        print(f"  Average quality score: {overall_quality:.2f}")
        
        if overall_quality >= 0.8:
            print("  ✅ EXCELLENT: Sample quality is very high")
        elif overall_quality >= 0.6:
            print("  ⚠️  GOOD: Sample quality is acceptable with minor issues")
        else:
            print("  ❌ POOR: Sample quality needs improvement")
            print("  RECOMMENDATION: Increase sample sizes or adjust stratification criteria")
        
        # Store validation results
        self.report_data['validation'] = {
            'overall_quality': overall_quality,
            'high_quality_count': high_quality_strata,
            'medium_quality_count': medium_quality_strata,
            'low_quality_count': low_quality_strata,
            'stratum_details': validation_results
        }
        
        return validation_results
    
    def create_final_analysis_dataset(self, sampled_strata):
        """
        Step 6: Create comprehensive final analysis dataset
        """
        print(f"\nSTEP 6: CREATING FINAL ANALYSIS DATASET")
        print("="*50)
        
        # Get list of selected bridge IDs
        selected_bridge_ids = []
        for stratum_name, stratum_df in sampled_strata.items():
            selected_bridge_ids.extend(stratum_df['structure_number'].tolist())
        
        # Filter longitudinal data to selected bridges
        final_dataset = self.df_with_strata[
            self.df_with_strata['structure_number'].isin(selected_bridge_ids)
        ].copy()
        
        # Summary statistics
        print(f"FINAL STRATIFIED DATASET SUMMARY:")
        print(f"  Total inspection records: {len(final_dataset):,}")
        print(f"  Unique bridges: {final_dataset['structure_number'].nunique():,}")
        print(f"  Active strata: {final_dataset['stratum'].nunique()}")
        
        if 'inspection_year' in final_dataset.columns:
            year_range = final_dataset['inspection_year'].agg(['min', 'max'])
            avg_records_per_bridge = len(final_dataset) / final_dataset['structure_number'].nunique()
            print(f"  Year span: {int(year_range['min'])} to {int(year_range['max'])}")
            print(f"  Average records per bridge: {avg_records_per_bridge:.1f}")
        
        # Detailed breakdowns
        bridge_level_summary = final_dataset.drop_duplicates('structure_number')
        
        print(f"\nDETAILED BREAKDOWN (Bridge Level):")
        
        print(f"  BY MATERIAL TYPE:")
        material_counts = bridge_level_summary['material_group'].value_counts()
        for material, count in material_counts.items():
            pct = count / len(bridge_level_summary) * 100
            print(f"    {material}: {count:,} bridges ({pct:.1f}%)")
        
        print(f"  BY AGE GROUP:")
        age_counts = bridge_level_summary['age_group'].value_counts()
        for age, count in age_counts.items():
            pct = count / len(bridge_level_summary) * 100
            print(f"    {age}: {count:,} bridges ({pct:.1f}%)")
        
        print(f"  BY EXPOSURE ENVIRONMENT:")
        exposure_counts = bridge_level_summary['exposure_group'].value_counts()
        for exposure, count in exposure_counts.items():
            pct = count / len(bridge_level_summary) * 100
            print(f"    {exposure}: {count:,} bridges ({pct:.1f}%)")
        
        print(f"\nFINAL STRATA COMPOSITION:")
        final_strata_counts = bridge_level_summary['stratum'].value_counts().sort_values(ascending=False)
        for stratum, count in final_strata_counts.items():
            pct = count / len(bridge_level_summary) * 100
            print(f"  {stratum}: {count:,} bridges ({pct:.1f}%)")
        
        # Store final dataset summary
        self.report_data['final_dataset'] = {
            'total_records': len(final_dataset),
            'unique_bridges': final_dataset['structure_number'].nunique(),
            'active_strata': final_dataset['stratum'].nunique(),
            'material_distribution': material_counts.to_dict(),
            'age_distribution': age_counts.to_dict(),
            'exposure_distribution': exposure_counts.to_dict(),
            'strata_distribution': final_strata_counts.to_dict()
        }
        
        return final_dataset
    
    def generate_thesis_tables(self, final_dataset, sampled_strata, output_dir="stratification_results"):
        """
        Generate publication-quality tables for thesis
        """
        print(f"\nGENERATING THESIS TABLES")
        print("="*50)
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        tables_generated = []
        
        # Table 1: Bridge Inventory Characteristics
        print("  Creating Table 1: Bridge Inventory Characteristics...")
        bridge_level = final_dataset.drop_duplicates('structure_number')
        
        inventory_data = {
            'Characteristic': [],
            'Count': [],
            'Percentage': []
        }
        
        # Material type breakdown
        inventory_data['Characteristic'].append('Material Type')
        inventory_data['Count'].append('')
        inventory_data['Percentage'].append('')
        
        for material in bridge_level['material_group'].value_counts().sort_index().items():
            inventory_data['Characteristic'].append(f'  {material[0].replace("_", " ").title()}')
            inventory_data['Count'].append(f'{material[1]:,}')
            inventory_data['Percentage'].append(f'{material[1]/len(bridge_level)*100:.1f}%')
        
        # Age group breakdown
        inventory_data['Characteristic'].append('Age Group')
        inventory_data['Count'].append('')
        inventory_data['Percentage'].append('')
        
        age_order = ['old', 'medium', 'new']
        age_counts = bridge_level['age_group'].value_counts()
        for age in age_order:
            if age in age_counts:
                inventory_data['Characteristic'].append(f'  {age.title()} (<1980, 1980-2000, >2000)')
                inventory_data['Count'].append(f'{age_counts[age]:,}')
                inventory_data['Percentage'].append(f'{age_counts[age]/len(bridge_level)*100:.1f}%')
        
        # Exposure environment
        inventory_data['Characteristic'].append('Exposure Environment')
        inventory_data['Count'].append('')
        inventory_data['Percentage'].append('')
        
        exposure_order = ['high_coastal', 'moderate_coastal', 'inland']
        exposure_counts = bridge_level['exposure_group'].value_counts()
        for exp in exposure_order:
            if exp in exposure_counts:
                inventory_data['Characteristic'].append(f'  {exp.replace("_", " ").title()}')
                inventory_data['Count'].append(f'{exposure_counts[exp]:,}')
                inventory_data['Percentage'].append(f'{exposure_counts[exp]/len(bridge_level)*100:.1f}%')
        
        # Total
        inventory_data['Characteristic'].append('Total Bridges')
        inventory_data['Count'].append(f'{len(bridge_level):,}')
        inventory_data['Percentage'].append('100.0%')
        
        table1 = pd.DataFrame(inventory_data)
        table1_path = output_path / "table1_bridge_inventory.csv"
        table1.to_csv(table1_path, index=False)
        tables_generated.append(table1_path)
        print(f"    ✅ Saved: {table1_path}")
        
        # Table 2: Stratification Distribution
        print("  Creating Table 2: Stratification Distribution...")
        
        strata_data = []
        for stratum_name, stratum_df in sampled_strata.items():
            material, age, exposure = stratum_name.split('_', 2)
            
            # Get longitudinal records for this stratum
            stratum_records = final_dataset[final_dataset['stratum'] == stratum_name]
            
            strata_data.append({
                'Stratum': stratum_name.replace('_', ' ').title(),
                'Material': material.replace('_', ' ').title(),
                'Age Group': age.title(),
                'Exposure': exposure.replace('_', ' ').title(),
                'Bridge Count': len(stratum_df),
                'Inspection Records': len(stratum_records),
                'Avg Records/Bridge': f"{len(stratum_records)/len(stratum_df):.1f}",
                'Percentage': f"{len(stratum_df)/len(bridge_level)*100:.1f}%"
            })
        
        table2 = pd.DataFrame(strata_data)
        table2 = table2.sort_values('Bridge Count', ascending=False)
        table2_path = output_path / "table2_stratification_distribution.csv"
        table2.to_csv(table2_path, index=False)
        tables_generated.append(table2_path)
        print(f"    ✅ Saved: {table2_path}")
        
        # Table 3: Condition Rating Summary by Stratum
        print("  Creating Table 3: Condition Rating Summary by Stratum...")
        
        condition_data = []
        for stratum_name in sampled_strata.keys():
            stratum_records = final_dataset[final_dataset['stratum'] == stratum_name]
            
            row = {
                'Stratum': stratum_name.replace('_', ' ').title(),
                'Bridge Count': stratum_records['structure_number'].nunique()
            }
            
            # Add condition ratings if available
            for cond_col in ['deck_cond', 'superstructure_cond', 'substructure_cond', 'condition_rating']:
                if cond_col in stratum_records.columns:
                    cond_values = pd.to_numeric(stratum_records[cond_col], errors='coerce').dropna()
                    if len(cond_values) > 0:
                        row[f'{cond_col.replace("_", " ").title()} Mean'] = f"{cond_values.mean():.2f}"
                        row[f'{cond_col.replace("_", " ").title()} Std'] = f"{cond_values.std():.2f}"
            
            condition_data.append(row)
        
        table3 = pd.DataFrame(condition_data)
        table3_path = output_path / "table3_condition_ratings_by_stratum.csv"
        table3.to_csv(table3_path, index=False)
        tables_generated.append(table3_path)
        print(f"    ✅ Saved: {table3_path}")
        
        # Table 4: Temporal Coverage
        if 'inspection_year' in final_dataset.columns:
            print("  Creating Table 4: Temporal Coverage...")
            
            # Use size() to count records instead of aggregating inspection_year
            yearly_stats = final_dataset.groupby('inspection_year').agg({
                'structure_number': 'nunique'
            })
            yearly_stats['Total Inspections'] = final_dataset.groupby('inspection_year').size()
            yearly_stats = yearly_stats.reset_index()
            yearly_stats.columns = ['Year', 'Unique Bridges', 'Total Inspections']
            
            # Add percentage
            yearly_stats['% of Total Bridges'] = (yearly_stats['Unique Bridges'] / 
                                                   final_dataset['structure_number'].nunique() * 100).round(1)
            
            table4_path = output_path / "table4_temporal_coverage.csv"
            yearly_stats.to_csv(table4_path, index=False)
            tables_generated.append(table4_path)
            print(f"    ✅ Saved: {table4_path}")
        
        print(f"\n  Total tables generated: {len(tables_generated)}")
        return tables_generated
    
    def generate_thesis_figures(self, final_dataset, sampled_strata, output_dir="stratification_results"):
        """
        Generate publication-quality figures for thesis
        """
        print(f"\nGENERATING THESIS FIGURES")
        print("="*50)
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Set publication-quality style
        plt.style.use('seaborn-v0_8-paper')
        sns.set_palette("husl")
        
        figures_generated = []
        
        # Figure 1: Stratification Distribution
        print("  Creating Figure 1: Stratification Distribution...")
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        bridge_level = final_dataset.drop_duplicates('structure_number')
        
        # Material distribution
        material_counts = bridge_level['material_group'].value_counts()
        axes[0].bar(range(len(material_counts)), material_counts.values, color='steelblue')
        axes[0].set_xticks(range(len(material_counts)))
        axes[0].set_xticklabels([x.replace('_', '\n') for x in material_counts.index], rotation=0)
        axes[0].set_ylabel('Number of Bridges', fontsize=11)
        axes[0].set_title('(a) Material Type Distribution', fontsize=12, fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)
        
        # Age distribution
        age_order = ['old', 'medium', 'new']
        age_counts = bridge_level['age_group'].value_counts()
        age_values = [age_counts.get(age, 0) for age in age_order]
        axes[1].bar(range(len(age_order)), age_values, color='forestgreen')
        axes[1].set_xticks(range(len(age_order)))
        axes[1].set_xticklabels(['Old\n(<1980)', 'Medium\n(1980-2000)', 'New\n(>2000)'])
        axes[1].set_ylabel('Number of Bridges', fontsize=11)
        axes[1].set_title('(b) Age Group Distribution', fontsize=12, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        # Exposure distribution
        exposure_order = ['high_coastal', 'moderate_coastal', 'inland']
        exposure_counts = bridge_level['exposure_group'].value_counts()
        exposure_values = [exposure_counts.get(exp, 0) for exp in exposure_order]
        axes[2].bar(range(len(exposure_order)), exposure_values, color='coral')
        axes[2].set_xticks(range(len(exposure_order)))
        axes[2].set_xticklabels(['High\nCoastal', 'Moderate\nCoastal', 'Inland'])
        axes[2].set_ylabel('Number of Bridges', fontsize=11)
        axes[2].set_title('(c) Exposure Environment Distribution', fontsize=12, fontweight='bold')
        axes[2].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        fig1_path = output_path / "figure1_stratification_distribution.png"
        plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
        plt.close()
        figures_generated.append(fig1_path)
        print(f"    ✅ Saved: {fig1_path}")
        
        # Figure 2: Condition Rating Distributions
        print("  Creating Figure 2: Condition Rating Distributions...")
        condition_cols = ['deck_cond', 'superstructure_cond', 'substructure_cond', 'condition_rating']
        available_cond_cols = [col for col in condition_cols if col in final_dataset.columns]
        
        if available_cond_cols:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            axes = axes.flatten()
            
            for idx, cond_col in enumerate(available_cond_cols):
                cond_data = pd.to_numeric(final_dataset[cond_col], errors='coerce').dropna()
                
                # Create histogram
                axes[idx].hist(cond_data, bins=9, range=(0, 9), color='steelblue', 
                              edgecolor='black', alpha=0.7)
                axes[idx].set_xlabel('Rating', fontsize=11)
                axes[idx].set_ylabel('Frequency', fontsize=11)
                axes[idx].set_title(f'{cond_col.replace("_", " ").title()}', 
                                   fontsize=12, fontweight='bold')
                axes[idx].grid(axis='y', alpha=0.3)
                
                # Add statistics text
                stats_text = f"Mean: {cond_data.mean():.2f}\nStd: {cond_data.std():.2f}\nN: {len(cond_data):,}"
                axes[idx].text(0.02, 0.98, stats_text, transform=axes[idx].transAxes,
                              verticalalignment='top', bbox=dict(boxstyle='round', 
                              facecolor='wheat', alpha=0.5), fontsize=9)
            
            plt.tight_layout()
            fig2_path = output_path / "figure2_condition_distributions.png"
            plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
            plt.close()
            figures_generated.append(fig2_path)
            print(f"    ✅ Saved: {fig2_path}")
        
        # Figure 3: Temporal Coverage
        if 'inspection_year' in final_dataset.columns:
            print("  Creating Figure 3: Temporal Coverage...")
            fig, ax = plt.subplots(figsize=(12, 6))
            
            yearly_counts = final_dataset['inspection_year'].value_counts().sort_index()
            yearly_bridges = final_dataset.groupby('inspection_year')['structure_number'].nunique().sort_index()
            
            ax2 = ax.twinx()
            
            ax.bar(yearly_counts.index, yearly_counts.values, alpha=0.7, color='steelblue', 
                   label='Inspection Records')
            ax2.plot(yearly_bridges.index, yearly_bridges.values, color='red', linewidth=2, 
                    marker='o', label='Unique Bridges')
            
            ax.set_xlabel('Year', fontsize=12)
            ax.set_ylabel('Number of Inspection Records', fontsize=12, color='steelblue')
            ax2.set_ylabel('Number of Unique Bridges', fontsize=12, color='red')
            ax.set_title('Temporal Coverage of Bridge Inspections', fontsize=14, fontweight='bold')
            
            ax.tick_params(axis='y', labelcolor='steelblue')
            ax2.tick_params(axis='y', labelcolor='red')
            
            ax.grid(axis='y', alpha=0.3)
            ax.legend(loc='upper left')
            ax2.legend(loc='upper right')
            
            plt.tight_layout()
            fig3_path = output_path / "figure3_temporal_coverage.png"
            plt.savefig(fig3_path, dpi=300, bbox_inches='tight')
            plt.close()
            figures_generated.append(fig3_path)
            print(f"    ✅ Saved: {fig3_path}")
        
        # Figure 4: Strata Size Distribution
        print("  Creating Figure 4: Strata Size Distribution...")
        fig, ax = plt.subplots(figsize=(14, 8))
        
        strata_counts = bridge_level['stratum'].value_counts().sort_values(ascending=True)
        
        # Create horizontal bar chart
        y_pos = np.arange(len(strata_counts))
        colors = plt.cm.viridis(np.linspace(0, 1, len(strata_counts)))
        
        bars = ax.barh(y_pos, strata_counts.values, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([s.replace('_', ' ').title() for s in strata_counts.index], fontsize=9)
        ax.set_xlabel('Number of Bridges', fontsize=12)
        ax.set_title('Bridge Distribution Across Strata', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, strata_counts.values)):
            ax.text(value + max(strata_counts.values)*0.01, i, f'{value:,}', 
                   va='center', fontsize=8)
        
        plt.tight_layout()
        fig4_path = output_path / "figure4_strata_distribution.png"
        plt.savefig(fig4_path, dpi=300, bbox_inches='tight')
        plt.close()
        figures_generated.append(fig4_path)
        print(f"    ✅ Saved: {fig4_path}")
        
        # Figure 5: Sample Quality Validation (if validation was performed)
        if 'validation' in self.report_data and self.report_data['validation']:
            print("  Creating Figure 5: Sample Quality Validation...")
            fig, ax = plt.subplots(figsize=(12, 8))
            
            validation_data = self.report_data['validation']['stratum_details']
            strata_names = list(validation_data.keys())
            quality_scores = [validation_data[s]['overall_quality'] for s in strata_names]
            
            # Sort by quality score
            sorted_pairs = sorted(zip(strata_names, quality_scores), key=lambda x: x[1])
            sorted_strata, sorted_scores = zip(*sorted_pairs)
            
            # Create color map based on quality
            colors = ['green' if s >= 0.8 else 'orange' if s >= 0.6 else 'red' for s in sorted_scores]
            
            y_pos = np.arange(len(sorted_strata))
            ax.barh(y_pos, sorted_scores, color=colors, alpha=0.7)
            ax.set_yticks(y_pos)
            ax.set_yticklabels([s.replace('_', ' ').title() for s in sorted_strata], fontsize=9)
            ax.set_xlabel('Quality Score', fontsize=12)
            ax.set_xlim([0, 1.0])
            ax.set_title('Sample Quality by Stratum', fontsize=14, fontweight='bold')
            ax.axvline(x=0.8, color='green', linestyle='--', alpha=0.5, label='High Quality (≥0.8)')
            ax.axvline(x=0.6, color='orange', linestyle='--', alpha=0.5, label='Medium Quality (≥0.6)')
            ax.grid(axis='x', alpha=0.3)
            ax.legend()
            
            plt.tight_layout()
            fig5_path = output_path / "figure5_sample_quality.png"
            plt.savefig(fig5_path, dpi=300, bbox_inches='tight')
            plt.close()
            figures_generated.append(fig5_path)
            print(f"    ✅ Saved: {fig5_path}")
        
        print(f"\n  Total figures generated: {len(figures_generated)}")
        return figures_generated
    
    def save_comprehensive_results(self, final_dataset, sampled_strata, output_prefix="florida_stratified", output_directory=None):
        """
        Save all results with comprehensive documentation
        """
        print(f"\nSTEP 7: SAVING COMPREHENSIVE RESULTS")
        print("="*50)
        
        # Create output directory
        if output_directory:
            output_path = Path(output_directory)
        else:
            output_path = Path("stratification_results")
        
        output_path.mkdir(parents=True, exist_ok=True)
        
        saved_files = {}
        
        # 1. Save complete stratified longitudinal dataset
        longitudinal_file = output_path / f"{output_prefix}_longitudinal_dataset.csv"
        final_dataset.to_csv(longitudinal_file, index=False)
        saved_files['longitudinal'] = str(longitudinal_file)
        print(f"✅ Longitudinal dataset: {longitudinal_file}")
        
        # Define base aggregation dictionary
        bridge_summary_agg = {
            'structure_kind': 'first',
            'year_built': 'first',
            'latitude': 'first',
            'longitude': 'first',
            'stratum': 'first',
            'material_group': 'first',
            'age_group': 'first',
            'exposure_group': 'first',
            'inspection_year': ['min', 'max', 'count']
        }

        # Add all condition rating columns
        condition_columns = ['deck_cond', 'superstructure_cond', 'substructure_cond', 'condition_rating']
        for col in condition_columns:
            if col in final_dataset.columns:
                bridge_summary_agg[col] = ['first', 'last', 'min', 'max', 'mean', 'count']

        bridge_summary = final_dataset.sort_values(['structure_number', 'inspection_year']).groupby('structure_number').agg(bridge_summary_agg).reset_index()
        
        # Flatten column names
        bridge_summary.columns = ['_'.join(col).strip('_') if col[1] else col[0] for col in bridge_summary.columns.values]
        
        bridge_file = output_path / f"{output_prefix}_bridge_characteristics.csv"
        bridge_summary.to_csv(bridge_file, index=False)
        saved_files['bridge_summary'] = str(bridge_file)
        print(f"✅ Bridge characteristics: {bridge_file}")
        
        # 3. Save detailed strata analysis
        strata_analysis = []
        for stratum_name, stratum_df in sampled_strata.items():
            material, age, exposure = stratum_name.split('_', 2)
            
            # Calculate stratum statistics
            year_built_clean = pd.to_numeric(stratum_df.get('year_built_clean', stratum_df.get('year_built', pd.Series())), errors='coerce')
            
            analysis_row = {
                'stratum': stratum_name,
                'material_group': material,
                'age_group': age, 
                'exposure_group': exposure,
                'bridge_count': len(stratum_df),
                'avg_year_built': year_built_clean.mean() if not year_built_clean.empty else None,
                'oldest_bridge': year_built_clean.min() if not year_built_clean.empty else None,
                'newest_bridge': year_built_clean.max() if not year_built_clean.empty else None
            }
            
            # Add condition rating statistics if available
            for cond_col in ['deck_cond', 'superstructure_cond', 'substructure_cond', 'condition_rating']:
                if cond_col in stratum_df.columns:
                    cond_data = pd.to_numeric(stratum_df[cond_col], errors='coerce').dropna()
                    if not cond_data.empty:
                        analysis_row[f'{cond_col}_mean'] = cond_data.mean()
                        analysis_row[f'{cond_col}_std'] = cond_data.std()
                        analysis_row[f'{cond_col}_min'] = cond_data.min()
                        analysis_row[f'{cond_col}_max'] = cond_data.max()
            
            strata_analysis.append(analysis_row)
        
        strata_df = pd.DataFrame(strata_analysis)
        strata_file = output_path / f"{output_prefix}_strata_analysis.csv"
        strata_df.to_csv(strata_file, index=False)
        saved_files['strata_analysis'] = str(strata_file)
        print(f"✅ Strata analysis: {strata_file}")
        
        # 4. Create implementation report
        report_lines = [
            "FLORIDA CONCRETE BRIDGE STRATIFICATION REPORT",
            "=" * 50,
            "",
            f"Implementation Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Total Bridges Analyzed: {final_dataset['structure_number'].nunique():,}",
            f"Total Inspection Records: {len(final_dataset):,}",
            f"Active Strata: {final_dataset['stratum'].nunique()}",
            "",
            "STRATIFICATION SCHEME:",
            "- Material Types: conventional, prestressed, other_concrete",
            "- Age Groups: old (<1980), medium (1980-2000), new (>2000)",
            "- Exposure: high_coastal, moderate_coastal, inland",
            "",
            "FINAL STRATA COMPOSITION:"
        ]
        
        final_strata_counts = final_dataset.drop_duplicates('structure_number')['stratum'].value_counts()
        for stratum, count in final_strata_counts.items():
            report_lines.append(f"  {stratum}: {count:,} bridges")
        
        report_lines.extend([
            "",
            "FILES CREATED:",
            f"  1. {longitudinal_file.name} - Complete time-series dataset",
            f"  2. {bridge_file.name} - Bridge characteristics summary", 
            f"  3. {strata_file.name} - Detailed strata analysis",
            f"  4. {output_prefix}_implementation_report.txt - This report",
            "",
            "NEXT STEPS:",
            "1. Use longitudinal dataset for Markov model development",
            "2. Consider stratum-specific models for different bridge types",
            "3. Apply temporal splitting for train/validation/test sets"
        ])
        
        report_file = output_path / f"{output_prefix}_implementation_report.txt"
        with open(report_file, 'w') as f:
            f.write('\n'.join(report_lines))
        saved_files['report'] = str(report_file)
        print(f"✅ Implementation report: {report_file}")
        
        # 5. Generate thesis tables
        print("\n" + "="*50)
        tables = self.generate_thesis_tables(final_dataset, sampled_strata, output_path)
        saved_files['thesis_tables'] = [str(t) for t in tables]
        
        # 6. Generate thesis figures
        print("\n" + "="*50)
        figures = self.generate_thesis_figures(final_dataset, sampled_strata, output_path)
        saved_files['thesis_figures'] = [str(f) for f in figures]
        
        return saved_files


def complete_florida_stratification(longitudinal_data_path=None, longitudinal_df=None, 
                                   target_bridges=4000, output_prefix="florida_stratified",
                                   output_directory=None):
    """
    Execute complete Florida concrete bridge stratification process with thesis report generation
    
    Parameters:
    -----------
    longitudinal_data_path : str
        Path to processed longitudinal CSV file
    longitudinal_df : pd.DataFrame  
        Pre-loaded longitudinal DataFrame
    target_bridges : int
        Target number of bridges in final sample
    output_prefix : str
        Prefix for all output files
    output_directory : str
        Directory path for outputs (default: "stratification_results")
    
    Returns:
    --------
    final_dataset : pd.DataFrame
        Stratified longitudinal dataset ready for Markov modeling
    stratifier : FloridaBridgeStratifier
        Stratifier object with all intermediate results
    """
    
    print("COMPLETE FLORIDA CONCRETE BRIDGE STRATIFICATION + SAMPLING")
    print("="*80)
    
    # Initialize stratifier
    stratifier = FloridaBridgeStratifier(
        longitudinal_data_path=longitudinal_data_path,
        longitudinal_df=longitudinal_df
    )
    
    # Step 1: Comprehensive data assessment
    strategy, target_size, yearly_counts = stratifier.assess_longitudinal_data_size()
    
    # Use provided target or calculated target
    final_target = target_bridges if target_bridges else target_size
    
    # Step 2: Define stratification scheme
    material_strata, age_strata, classify_exposure = stratifier.define_concrete_stratification_scheme()
    
    # Step 3: Apply comprehensive stratification
    strata_dfs, strata_assignments = stratifier.apply_comprehensive_stratification(
        material_strata, age_strata, classify_exposure
    )
    
    # Step 4: Intelligent sampling within strata
    if strategy in ["SAMPLING_REQUIRED", "SELECTIVE_SAMPLING"]:
        sampled_strata = stratifier.sample_within_strata(strata_dfs, final_target)
        
        # Step 5: Validate sample quality
        validation_results = stratifier.validate_sample_quality(strata_dfs, sampled_strata)
    else:
        # Use all bridges in valid strata
        min_size = 30
        sampled_strata = {name: df for name, df in strata_dfs.items() if len(df) >= min_size}
        validation_results = None
        print(f"Using all bridges in strata with ≥{min_size} bridges")
    
    # Step 6: Create final comprehensive dataset
    final_dataset = stratifier.create_final_analysis_dataset(sampled_strata)
    
    # Step 7: Save comprehensive results (includes thesis tables and figures)
    saved_files = stratifier.save_comprehensive_results(
        final_dataset, sampled_strata, output_prefix, output_directory
    )
    
    print(f"\n" + "="*80)
    print("🎉 STRATIFICATION IMPLEMENTATION COMPLETE!")
    print(f"")
    print(f"FINAL RESULTS:")
    print(f"  📊 Inspection records: {len(final_dataset):,}")
    print(f"  🌉 Unique bridges: {final_dataset['structure_number'].nunique():,}")
    print(f"  📈 Active strata: {final_dataset['stratum'].nunique()}")
    print(f"  💾 Files created: {len(saved_files)}")
    print(f"")
    print(f"KEY OUTPUT FILES:")
    for file_type, filename in saved_files.items():
        if isinstance(filename, list):
            print(f"  📁 {file_type}: {len(filename)} files")
            for f in filename:
                print(f"      - {Path(f).name}")
        else:
            print(f"  📁 {file_type}: {Path(filename).name}")
    print(f"")
    
    # Verify condition columns in final dataset
    print(f"\nFINAL DATASET CONDITION COLUMNS:")
    condition_cols = ['deck_cond', 'superstructure_cond', 'substructure_cond', 'condition_rating']
    for col in condition_cols:
        if col in final_dataset.columns:
            non_null = final_dataset[col].notna().sum()
            unique_vals = final_dataset[col].nunique()
            print(f"  ✅ {col}: {non_null:,} non-null values, {unique_vals} unique values")
        else:
            print(f"  ❌ {col}: MISSING FROM FINAL DATASET")
    
    print(f"\n✅ READY FOR MARKOV MODEL DEVELOPMENT!")
    print(f"✅ THESIS TABLES AND FIGURES GENERATED!")
    print("="*80)
    
    return final_dataset, stratifier

# Usage examples
if __name__ == "__main__":
    print("FLORIDA CONCRETE BRIDGE STRATIFICATION TOOLKIT")
    print("="*60)
    print()
    print("USAGE OPTIONS:")
    print()
    # Option 1: Load from saved file
    final_data, stratifier = complete_florida_stratification(
        longitudinal_data_path='/Users/sandrahkweziwanyama/Documents/MscComputerScience/1-IU-International-University/Year 2/SemesterFour-Thesis/Model/processed_florida_nbi/florida_concrete_bridges_longitudinal.csv',
        target_bridges=5000,
        output_directory='stratification_results'
        )
    print(")")
    print()
    print("# Option 2: Use existing DataFrame")
    print("final_data, stratifier = complete_florida_stratification(")
    print("    longitudinal_df=your_florida_data,")
    print("    target_bridges=5000,")
    print("    output_directory='stratification_results'")
    print(")")
    print()
    print("Ready to stratify your Florida longitudinal bridge data!")
