from datetime import datetime

RATE_PER_HOUR = 20  # ₹20 ph

def compute_fee(entry_time_str, exit_time_str):
    """parking fee based on entry and exit time"""
    fmt = "%Y-%m-%d %H:%M:%S"
    entry_time = datetime.strptime(entry_time_str, fmt)
    exit_time = datetime.strptime(exit_time_str, fmt)
    delta = exit_time - entry_time
    hours = delta.total_seconds() / 3600
    fee = max(1, round(hours)) * RATE_PER_HOUR
    return fee
