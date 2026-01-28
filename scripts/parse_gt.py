def parse_gt_file(gt_path):
    suspicious_codes = {"1", "2", "3", "6"}

    suspicious_events = 0
    normal_events = 0

    with open(gt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue

            code = parts[2]

            if code in suspicious_codes:
                suspicious_events += 1
            elif code == "5":
                normal_events += 1

    # Decision rule
    if suspicious_events > normal_events:
        return 1
    else:
        return 0
