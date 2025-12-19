"""
Prepare Data for Stratification
Maps raw NBI columns to expected stratifier column names
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

print("="*80)
print("DATA PREPARATION FOR STRATIFICATION")
print("="*80)
print()

# Load the longitudinal file
longitudinal_file = Path("processed_florida_nbi/florida_concrete_bridges_longitudinal.csv")

if not longitudinal_file.exists():
    print("ERROR: Longitudinal file not found!")
    sys.exit(1)

print(f"Loading: {longitudinal_file}")
sys.stdout.flush()

df = pd.read_csv(longitudinal_file, low_memory=False)

print(f"Loaded: {len(df):,} records")
print(f"Bridges: {df['structure_number'].nunique():,}")
print()

# Show available columns
print("Checking available columns...")
print(f"Total columns: {len(df.columns)}")
print()

# Find condition rating columns
condition_cols = [c for c in df.columns if 'COND' in c.upper() or 'RATING' in c.upper()]
print(f"Found {len(condition_cols)} condition-related columns:")
for col in condition_cols[:10]:
    print(f"  • {col}")
if len(condition_cols) > 10:
    print(f"  ... and {len(condition_cols) - 10} more")
print()

# Find structure kind columns
structure_cols = [c for c in df.columns if 'KIND' in c.upper() or 'TYPE' in c.upper() or 'MATERIAL' in c.upper()]
print(f"Found {len(structure_cols)} structure-related columns:")
for col in structure_cols[:10]:
    print(f"  • {col}")
print()

# Map NBI columns to expected names
print("Mapping NBI columns to stratifier expected names...")
print()

# Common NBI column mappings
column_mapping = {
    # Structure kind/material
    'STRUCTURE_KIND_043A': 'structure_kind',
    'KIND_OF_MATERIAL_AND_OR_DESIGN_043A': 'structure_kind',
    
    # Condition ratings
    'DECK_COND_058': 'deck_cond',
    'SUPERSTRUCTURE_COND_059': 'superstructure_cond',
    'SUBSTRUCTURE_COND_060': 'substructure_cond',
    
    # Other important fields
    'YEAR_BUILT_027': 'year_built',
    'LAT_016': 'latitude',
    'LONG_017': 'longitude',
    'STRUCTURE_LEN_MT_049': 'length',
}

# Apply column renaming
renamed_count = 0
for old_name, new_name in column_mapping.items():
    if old_name in df.columns:
        df = df.rename(columns={old_name: new_name})
        renamed_count += 1
        print(f"✓ Mapped {old_name} → {new_name}")

print()
print(f"Renamed {renamed_count} columns")
print()

# Create condition_rating if it doesn't exist
if 'condition_rating' not in df.columns:
    print("Creating condition_rating from deck/super/sub ratings...")
    
    # Check which condition columns we have
    has_deck = 'deck_cond' in df.columns
    has_super = 'superstructure_cond' in df.columns
    has_sub = 'substructure_cond' in df.columns
    
    if has_deck and has_super and has_sub:
        # Convert to numeric
        df['deck_cond'] = pd.to_numeric(df['deck_cond'], errors='coerce')
        df['superstructure_cond'] = pd.to_numeric(df['superstructure_cond'], errors='coerce')
        df['substructure_cond'] = pd.to_numeric(df['substructure_cond'], errors='coerce')
        
        # Calculate minimum (worst condition)
        df['condition_rating'] = df[['deck_cond', 'superstructure_cond', 'substructure_cond']].min(axis=1)
        print("✓ Created condition_rating as minimum of deck/super/sub")
    else:
        print("⚠ WARNING: Missing some condition columns")
        print(f"  deck_cond: {'YES' if has_deck else 'NO'}")
        print(f"  superstructure_cond: {'YES' if has_super else 'NO'}")
        print(f"  substructure_cond: {'YES' if has_sub else 'NO'}")
        df['condition_rating'] = np.nan
else:
    print("✓ condition_rating already exists")

print()

# Check structure_kind
if 'structure_kind' not in df.columns:
    print("⚠ WARNING: structure_kind column not found")
    print("  Checking alternatives...")
    
    # Try to find it with different names
    alternatives = [c for c in df.columns if 'KIND' in c.upper() or ('MATERIAL' in c.upper() and 'DESIGN' in c.upper())]
    if alternatives:
        print(f"  Found potential alternatives: {alternatives}")
        # Use first alternative
        df = df.rename(columns={alternatives[0]: 'structure_kind'})
        print(f"  Using {alternatives[0]} as structure_kind")
    else:
        print("  No alternatives found - creating placeholder")
        df['structure_kind'] = 1  # Default to conventional concrete
else:
    print("✓ structure_kind exists")

print()

# Summary of key columns
print("Final column check:")
required_cols = ['structure_number', 'inspection_year', 'structure_kind', 
                 'deck_cond', 'superstructure_cond', 'substructure_cond', 'condition_rating']

for col in required_cols:
    if col in df.columns:
        non_null = df[col].notna().sum()
        pct = (non_null / len(df)) * 100
        print(f"  ✓ {col}: {non_null:,} non-null ({pct:.1f}%)")
    else:
        print(f"  ✗ {col}: MISSING")

print()

# Save prepared data
output_file = Path("processed_florida_nbi/florida_concrete_bridges_prepared_for_stratification.csv")
print(f"Saving prepared data to: {output_file}")
sys.stdout.flush()

df.to_csv(output_file, index=False)

print("✓ Saved!")
print()
print("="*80)
print("DATA PREPARATION COMPLETE")
print("="*80)
print()
print("Now run stratification with the prepared file:")
print(f"  python -u run_stratification_prepared.py")
print()