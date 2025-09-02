import pandas as pd
import numpy as np

def clean_dataset(df, is_synthetic=False):
    # Standardize column names
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # 🏷 Rename synthetic-specific columns
    rename_dict = {
        'process': 'process_name',
        'access_type': 'operation',
        'memory_address': 'path'
    }
    df.rename(columns=rename_dict, inplace=True)

    #  Drop rows missing essential data
    essential_cols = ['process_name', 'pid', 'operation', 'path', 'timestamp']
    df.dropna(subset=essential_cols, inplace=True)

    #  Convert timestamp columns
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['completion_time'] = pd.to_datetime(df['completion_time'], errors='coerce')
    df.dropna(subset=['timestamp', 'completion_time'], inplace=True)

    # ⏱ Extract useful time features
    df['hour'] = df['timestamp'].dt.hour
    df['minute'] = df['timestamp'].dt.minute
    df['second'] = df['timestamp'].dt.second
    df['dayofweek'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)

    #  Add source label
    df['source_type'] = 'synthetic' if is_synthetic else 'real'

    #  Ensure key numerical features are usable
    numeric_cols = ['duration', 'latency', 'page_number', 'frequency']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col].fillna(df[col].median(), inplace=True)  # Fill NaNs with median

    # Final selected columns (including your required features)
    selected_cols = [
        'process_name', 'pid', 'operation', 'path', 'timestamp', 'completion_time', 
        'duration', 'latency', 'page_number', 'frequency',
        'hour', 'minute', 'second', 'dayofweek', 'is_weekend',
        'source_type'
    ]

    return df[selected_cols]

#  File paths
real_path = "C:/Users/aaroh/OneDrive/Desktop/Smart page replacement/Data/real_compatible_2.csv"
synthetic_path = "C:/Users/aaroh/OneDrive/Desktop/Smart page replacement/Data/synthetic_input2.csv"

#  Load data
df_real = pd.read_csv(real_path)
df_synth = pd.read_csv(synthetic_path)

#  Clean data
df_real_cleaned = clean_dataset(df_real, is_synthetic=False)
df_synth_cleaned = clean_dataset(df_synth, is_synthetic=True)

#  Merge both
merged_df = pd.concat([df_real_cleaned, df_synth_cleaned], ignore_index=True)

#  Save result
merged_df.to_csv("C:/Users/aaroh/OneDrive/Desktop/Smart page replacement/Data/cleaned_combined3.csv", index=False)

#  Done
print(" Merged data cleaning complete.")
print(" Output file: merged_cleaned_data.csv")
print(f" Final shape: {merged_df.shape}")
print(f" Features included: {list(merged_df.columns)}")
