"""Pure calculation from AI-team line.py, with no physical camera access.

Nominal tyre radii are estimates. Use measured geometry for calibrated operation.
"""
import math
import re


def parse_sku(sku):
    match = re.fullmatch(r"\s*(\d{2,3})\s*/\s*(\d{2,3})\s*[Rr]\s*(\d{2})\s*", sku)
    if not match:
        raise ValueError("Use a tyre specification like 195/75 R15")
    width, aspect, rim = map(int, match.groups())
    if width <= 0 or not 0 < aspect <= 100 or rim <= 0:
        raise ValueError("Tyre specification contains invalid dimensions")
    sidewall_h = width * aspect / 100.0
    rim_mm = rim * 25.4
    return {"sku": f"{width}/{aspect} R{rim}", "section_width_mm": width,
            "sidewall_height_mm": sidewall_h, "rim_diameter_mm": rim_mm,
            "nominal_od_mm": rim_mm + 2 * sidewall_h}


def calculate_station_rates(sku, rpm, resolution_mm_line=0.125, crown_mm=16.0):
    """Return rounded-up rates as in line.py for 5 independent logical roles.

    Mid-sidewall reference, nominal OD, crown thickness 16mm follow line.py defaults.
    """
    tyre = parse_sku(sku)
    if not all(math.isfinite(v) and v > 0 for v in (rpm, resolution_mm_line, crown_mm)):
        raise ValueError("RPM, resolution and crown must be positive finite numbers")
    rim_r = tyre["rim_diameter_mm"] / 2
    sw_r = rim_r + tyre["sidewall_height_mm"] / 2
    tread_r = tyre["nominal_od_mm"] / 2
    radii = {"bead": rim_r, "sidewall1": sw_r, "sidewall2": sw_r,
             "innerwall": tread_r - crown_mm, "tread": tread_r}
    if any(r <= 0 for r in radii.values()):
        raise ValueError("Calculated scan radius must be positive")
    results = {"_tyre": tyre}
    for station, radius in radii.items():
        rate = 2 * math.pi * radius * rpm / (60 * resolution_mm_line)
        results[station] = {"line_rate_hz": math.ceil(rate), "reference_radius_mm": radius,
                            "required_line_rate_hz": rate}
    return results


def recommend_exposure_us(line_rate_hz, existing_exposure_us, timing_margin=0.15):
    """Preserve a compatible exposure; otherwise lower it for line-period margin.

    This is a *timing ceiling*, not an automatic brightness/exposure controller.
    The real camera may need a lower value due to sensor readout or other limits.
    """
    rate = float(line_rate_hz)
    exposure = float(existing_exposure_us)
    if not (math.isfinite(rate) and rate > 0):
        raise ValueError("Line rate must be positive and finite")
    if not (math.isfinite(exposure) and exposure > 0):
        raise ValueError("Current exposure must be positive and finite")
    if not (math.isfinite(timing_margin) and 0 <= timing_margin < 1):
        raise ValueError("Exposure timing margin must be between 0 and 1")
    upper = (1_000_000.0 / rate) * (1.0 - timing_margin)
    # Round down rather than to nearest: avoid rounding over the timing ceiling.
    upper = math.floor(upper * 1000) / 1000
    if upper <= 0:
        raise ValueError("Calculated exposure would be too small")
    return min(exposure, upper)
