import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_synthetic_trace(n_rows=1000):
    base_time = datetime.now()
    access_types = ['RegOpenKey', 'RegQueryKey', 'RegCloseKey']
    data = []

    for i in range(n_rows):
        timestamp = base_time + timedelta(milliseconds=i * random.randint(1, 5))
        duration = round(np.random.exponential(0.00002), 8)
        completion_time = timestamp + timedelta(seconds=duration)
        latency = round(duration * np.random.uniform(0.9, 1.1), 8)
        page_number = random.randint(0, 1000)
        frequency = random.randint(1, 2000)
        pid = random.choice([1234, 5678, 9101])
        process = random.choice(["chrome.exe", "python.exe", "svchost.exe"])
        access_type = random.choice(access_types)
        memory_address = f"0x{random.randint(1000000, 9999999):x}"

        data.append([
            process, pid, access_type, memory_address, timestamp.strftime('%Y-%m-%d %H:%M:%S.%f'),
            duration, completion_time.strftime('%Y-%m-%d %H:%M:%S.%f'), latency, page_number, frequency
        ])

    columns = [
        'process', 'pid', 'access_type', 'memory_address', 'timestamp',
        'duration', 'completion_time', 'latency', 'page_number', 'frequency'
    ]
    return pd.DataFrame(data, columns=columns)

# Generate and save
df = generate_synthetic_trace(3000)
df.to_csv("synthetic_input2.csv", index=False)
print(" Generated synthetic_memory_trace.csv")
