def cpu_list(value):
    cpus = set()
    for item in value.strip().split(","):
        if item:
            low, _, high = item.partition("-")
            cpus.update(range(int(low), int(high or low) + 1))
    return sorted(cpus)


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""
