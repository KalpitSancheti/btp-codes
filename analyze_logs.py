import csv
import statistics

log_file = r"c:\Users\asus\btp\sac_training_logs_v2_20250919_123558\training_log.csv"

max_y_values = []
collision_types = []
termination_reasons = []
episodes_analyzed = 0

try:
    with open(log_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ep = int(row['episode'])
                if ep > 2900:
                    max_y = float(row['max_y_distance'])
                    max_y_values.append(max_y)
                    collision_types.append(row.get('collision_type', 'unknown'))
                    termination_reasons.append(row.get('termination_reason', 'unknown'))
                    episodes_analyzed += 1
            except ValueError:
                continue

    if episodes_analyzed > 0:
        print(f"Analyzed {episodes_analyzed} episodes (from 2901 onwards)")
        print(f"Global Max Y: {max(max_y_values):.2f}")
        print(f"Average Max Y: {statistics.mean(max_y_values):.2f}")
        
        print("\nCollision Types:")
        from collections import Counter
        print(Counter(collision_types))
        
        print("\nTermination Reasons:")
        print(Counter(termination_reasons))
        
        # Check specifically for window area failures (approx y=25)
        window_failures = [y for y in max_y_values if 20 < y < 28]
        print(f"\nFailures near window (20m < y < 28m): {len(window_failures)} / {episodes_analyzed}")
    else:
        print("No episodes found > 2900")

except Exception as e:
    print(f"Error analyzing logs: {e}")
