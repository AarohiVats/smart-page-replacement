import pandas as pd
import hashlib

# Load ProcMon log file (logfile.csv)
file_path = "logfile.csv"  # Update with your actual file path
df = pd.read_csv(file_path)

# Preview the first few rows to check available columns
print("Columns in CSV:", df.columns)
print(df.head())

# Define relevant columns based on ProcMon export
procmon_columns = {
    "Process Name": "Process",  # Process name
    "PID": "PID",  # Process ID
    "Operation": "Access Type",  # ReadFile, WriteFile, etc.
    "Path": "Memory Address",  # File/Memory path (used for page numbers)
    "Time of Day": "Timestamp",  # Time when access occurred
    "Duration": "Duration",  # Access duration (if available)
    "Completion Time": "Completion Time"  # Completion timestamp (if available)
}

# Select only required columns and rename them
df = df[list(procmon_columns.keys())].rename(columns=procmon_columns)

# Convert timestamps to datetime format
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df["Completion Time"] = pd.to_datetime(df["Completion Time"], errors="coerce")

# Calculate Latency (Completion Time - Start Time)
df["Latency"] = (df["Completion Time"] - df["Timestamp"]).dt.total_seconds()

# Simulate Page Numbers by hashing Memory Address
def hash_to_page(address):
    return int(hashlib.md5(str(address).encode()).hexdigest(), 16) % 1000  # Generates 1000 unique pages

df["Page Number"] = df["Memory Address"].apply(lambda x: hash_to_page(x) if pd.notna(x) else -1)

# Count access frequency for each page per process
df["Frequency"] = df.groupby(["PID", "Page Number"])["Page Number"].transform("count")

# Drop duplicate memory accesses to keep unique references
df = df.drop_duplicates(subset=["PID", "Page Number", "Access Type"])

# Save the processed dataset
output_file = "synthetic_data.csv"
df.to_csv(output_file, index=False)

print(f"Processed data saved to {output_file}")
