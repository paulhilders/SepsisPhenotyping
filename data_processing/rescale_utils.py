"""
Utility functions for reversing feature normalization.

Provides helpers to:
- Rescale normalized continuous variables (e.g., height, weight)
  back to their original units.
- Map normalized age encodings back to age groups or approximate
  midpoint ages.

"""

def rescale(normalized_data, min_range, max_range, min_val, max_val):
    """
    Rescale normalized data back to original range.
    
    Args:
        normalized_data: Data in normalized range [min_range, max_range]
        min_range: Minimum value of normalized range (typically -1)
        max_range: Maximum value of normalized range (typically 1)
        min_val: Minimum value of original range
        max_val: Maximum value of original range
    
    Returns:
        Data rescaled to original range [min_val, max_val]
    """
    return (normalized_data - min_range) / (max_range - min_range) * (max_val - min_val) + min_val

def rescale_height(height_norm):
    """Rescale normalized height back to centimeters."""
    return rescale(height_norm, -1, 1, 155, 195)

def rescale_weight(weight_norm):
    """Rescale normalized weight back to kilograms."""
    return rescale(weight_norm, -1, 1, 55, 115)

def get_age_group(age_norm):
    """Convert normalized age back to age group string."""
    age_mapping = {
        -1.0: "18-29",
        -0.6667: "30-39", 
        -0.3333: "40-49",
        0.0: "50-59",
        0.3333: "60-69",
        0.6667: "70-79",
        1.0: "80+"
    }
    # Find closest normalized value
    closest_norm = min(age_mapping.keys(), key=lambda x: abs(x - age_norm))
    return age_mapping[closest_norm]

def get_age_midpoint(age_norm):
    """Convert normalized age to approximate midpoint age in years."""
    age_midpoints = {
        -1.0: 23.5,     # Midpoint of 18-29
        -0.6667: 34.5,  # Midpoint of 30-39
        -0.3333: 44.5,  # Midpoint of 40-49
        0.0: 54.5,      # Midpoint of 50-59
        0.3333: 64.5,   # Midpoint of 60-69
        0.6667: 74.5,   # Midpoint of 70-79
        1.0: 85         # Approximate midpoint for 80+
    }
    # Find closest normalized value
    closest_norm = min(age_midpoints.keys(), key=lambda x: abs(x - age_norm))
    return age_midpoints[closest_norm] 