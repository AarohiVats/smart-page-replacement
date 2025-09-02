import pandas as pd
import numpy as np
import hashlib

# Load real ProcMon CSV
real_data = pd.read_csv("C:/Users/aaroh/OneDrive/Desktop/Smart page replacement/Data/real_input2.csv")

# Normalize column names
real_data.columns = real_data.columns.str.strip().str.lower().str.replace(" ", "_")

# Rename and create required fields
converted = pd.DataFrame()
converted["process"] = real_data["process_name"]
converted["pid"] = real_data["pid"]
converted["access_type"] = real_data["operation"]
converted["memory_address"] = real_data["path"]

# Convert "time_of_day" as timestamp
converted["timestamp"] = pd.to_datetime(real_data["time_of_day"], errors="coerce")

# Convert "completion_time" into consistent datetime (optional)
converted["completion_time"] = pd.to_datetime(real_data["completion_time"], errors="coerce")

# Duration & Latency as numeric
converted["duration"] = pd.to_numeric(real_data["duration"], errors="coerce")
converted["latency"] = converted["duration"]  # Approximation

# Simulate Page Number from path hash
def hash_path(path):
    return int(hashlib.sha256(str(path).encode()).hexdigest(), 16) % 1000

converted["page_number"] = real_data["path"].apply(hash_path)

# Calculate Frequency per path
converted["frequency"] = real_data.groupby("path")["path"].transform("count")

# Reorder columns to match synthetic
converted = converted[
    ["process", "pid", "access_type", "memory_address", "timestamp",
     "duration", "completion_time", "latency", "page_number", "frequency"]
]

# Save to CSV
converted.to_csv("real_to_synthetic_2.csv", index=False)

print("✅ Converted real data saved as 'real_converted_to_synthetic_format.csv'")
print("📊 Sample:\n", converted.head())
