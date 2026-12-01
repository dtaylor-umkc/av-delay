"""Calculate AV intervals from complete atrial cycles.

Cycles with zero or multiple ventricular crossings are recorded and skipped.
This module does not extend integration or determine GP suitability.
"""

from p01_av_model import ModelParameters
from p02_av_solver import solve_av_model
from p03_av_events import atrial_upward_crossing, ventricular_upward_crossing


# ------------------------------------------------------------
# CALCULATE INTERVALS FROM ALREADY-DETECTED EVENTS
# ------------------------------------------------------------

def collect_av_intervals(
    atrial_times,
    ventricular_times,
    discard_before=80.0,
    target_count=200,
    milliseconds_per_unit=100.0
):
    """Collect valid AV intervals while recording invalid cycles.

    Returns a dictionary containing the valid intervals, a record
    for every examined cycle, and the configuration's current status.

    An incomplete result is NOT automatically a rejected configuration:
    integration may simply need to continue beyond its current end.
    """

    if target_count < 1:
        raise ValueError("target_count must be at least 1")

    intervals_ms = []
    cycle_records = []
    invalid_count = 0

    # Each pair of consecutive atrial events bounds one complete cycle.
    # The final atrial event alone does not define a complete cycle.
    for index in range(len(atrial_times) - 1):

        cycle_start = atrial_times[index]
        cycle_end = atrial_times[index + 1]

        # The previous experiment excluded the early transient.
        if cycle_start < discard_before:
            continue

        # Find ventricular events STRICTLY inside this atrial cycle.
        ventricular_events = [
            time for time in ventricular_times
            if cycle_start < time < cycle_end
        ]

        event_count = len(ventricular_events)
        is_valid = (event_count == 1)
        interval_ms = None

        if is_valid:
            interval_ms = (
                ventricular_events[0] - cycle_start
            ) * milliseconds_per_unit

            intervals_ms.append(interval_ms)
        else:
            invalid_count += 1

        # Preserve a record of valid AND invalid complete cycles.
        cycle_records.append({
            "atrial_start": cycle_start,
            "atrial_end": cycle_end,
            "ventricular_count": event_count,
            "valid": is_valid,
            "interval_ms": interval_ms
        })


    # We keep all available valid intervals in the raw result.
    # A target of 200 does not truncate the underlying measurements.
    enough_intervals = (len(intervals_ms) >= target_count)

    if enough_intervals:
        status = "target_reached"
    else:
        status = "incomplete"

    return {
        "status": status,
        "valid_intervals_ms": intervals_ms,
        "cycle_records": cycle_records,
        "valid_count": len(intervals_ms),
        "invalid_count": invalid_count,
        "target_count": target_count
    }


# ------------------------------------------------------------
# INITIAL TEST USING THE EXISTING 240-UNIT INTEGRATION
# ------------------------------------------------------------

if __name__ == "__main__":

    parameters = ModelParameters()
    initial_state = [0.1, 0.1, -0.1, 0.1]

    solution = solve_av_model(
        parameters=parameters,
        initial_state=initial_state,
        events=[atrial_upward_crossing, ventricular_upward_crossing]
    )

    print("AV interval collection")
    print("----------------------")
    print(f"Solver successful: {solution.success}")
    print(f"Final integration time: {solution.t[-1]:.6f}")

    if not solution.success:
        print("Integration failed; event analysis was not performed.")
    else:
        atrial_times = solution.t_events[0]
        ventricular_times = solution.t_events[1]

        result = collect_av_intervals(
            atrial_times=atrial_times,
            ventricular_times=ventricular_times
        )

        print()
        print(f"Status: {result['status']}")
        print(f"Complete cycles examined: {len(result['cycle_records'])}")
        print(f"Valid cycles: {result['valid_count']}")
        print(f"Invalid cycles: {result['invalid_count']}")
        print("First five valid AV intervals (ms):")

        for interval in result["valid_intervals_ms"][:5]:
            print(f"  {interval:.8f}")

        print("First five cycle records:")
        for record in result["cycle_records"][:5]:
            print(
                f"  start={record['atrial_start']:.6f}, "
                f"ventricular events={record['ventricular_count']}, "
                f"AV (ms)={record['interval_ms']}"
            )
