def load_gt_segments(gt_path):
    segments = []

    with open(gt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue

            start = int(parts[0])
            end = int(parts[1])
            code = parts[2]

            segments.append((start, end, code))

    return segments
