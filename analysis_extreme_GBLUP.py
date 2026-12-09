#%%
import re
from pathlib import Path

import numpy as np
import pandas as pd


#%%
# ============================================================
# Settings
# ============================================================

log_file = Path("extreme_GBLUP.log")

# Output prefix
output_prefix = "reml_errors"


#%%
# ============================================================
# Read log file
# ============================================================

text = log_file.read_text(encoding="utf-8")

print(f"Loaded: {log_file}")
print(f"Number of lines: {len(text.splitlines())}")


#%%
# ============================================================
# Regular expressions
# ============================================================

# Fixed effects
#
# Example:
# Intercept                true    88.982   est    89.051
#
fixed_pattern = re.compile(
    r"^\s*(?P<parameter>.+?)\s+"
    r"true\s+(?P<true>[+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s+"
    r"est\s+(?P<estimated>[+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)"
)

# Variance components
#
# Examples:
# sigma_g    true    1.000   est    1.031
# h[env_01]  true    1.019   est    1.007
#
variance_pattern = re.compile(
    r"^\s*(?P<parameter>\S+)\s+"
    r"true\s+(?P<true>[+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s+"
    r"est\s+(?P<estimated>[+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)"
)


#%%
# ============================================================
# Parse fixed effects and variance components
# ============================================================

fixed_effects = []
variance_components = []

section = None

for line in text.splitlines():

    stripped = line.strip()

    # Detect section
    if stripped == "fixed effects":
        section = "fixed"
        continue

    if stripped == "variance components":
        section = "variance"
        continue

    # --------------------------------------------------------
    # Fixed effects
    # --------------------------------------------------------

    if section == "fixed":

        match = fixed_pattern.match(line)

        if match:
            fixed_effects.append({
                "parameter": match.group("parameter").strip(),
                "true": float(match.group("true")),
                "estimated": float(match.group("estimated")),
            })

    # --------------------------------------------------------
    # Variance components
    # --------------------------------------------------------

    elif section == "variance":

        match = variance_pattern.match(line)

        if match:
            variance_components.append({
                "parameter": match.group("parameter"),
                "true": float(match.group("true")),
                "estimated": float(match.group("estimated")),
            })


# Convert to DataFrames
fixed_df = pd.DataFrame(fixed_effects)
variance_df = pd.DataFrame(variance_components)

print(f"Fixed effects found: {len(fixed_df)}")
print(f"Variance components found: {len(variance_df)}")


#%%
# ============================================================
# Calculate errors
# ============================================================

def calculate_errors(df):

    df = df.copy()

    # Signed error
    df["error"] = df["estimated"] - df["true"]

    # Absolute error
    df["abs_error"] = df["error"].abs()

    # Signed percentage error
    #
    # Positive = overestimation
    # Negative = underestimation
    #
    df["error_pct"] = np.where(
        df["true"].abs() > 0,
        100 * df["error"] / df["true"].abs(),
        np.nan
    )

    # Absolute percentage error
    df["abs_error_pct"] = df["error_pct"].abs()

    return df


fixed_df = calculate_errors(fixed_df)
variance_df = calculate_errors(variance_df)


#%%
# ============================================================
# Display fixed effects
# ============================================================

fixed_display = fixed_df[
    [
        "parameter",
        "true",
        "estimated",
        "error",
        "abs_error",
        "error_pct",
        "abs_error_pct",
    ]
]

print("\n" + "=" * 100)
print("FIXED EFFECTS")
print("=" * 100)

print(
    fixed_display.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


#%%
# ============================================================
# Display variance components
# ============================================================

variance_display = variance_df[
    [
        "parameter",
        "true",
        "estimated",
        "error",
        "abs_error",
        "error_pct",
        "abs_error_pct",
    ]
]

print("\n" + "=" * 100)
print("VARIANCE COMPONENTS")
print("=" * 100)

print(
    variance_display.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


#%%
# ============================================================
# Summary statistics
# ============================================================

def calculate_summary(df, name):

    error = df["error"]

    return {
        "section": name,
        "n": len(df),

        "mean_abs_error":
            df["abs_error"].mean(),

        "median_abs_error":
            df["abs_error"].median(),

        "RMSE":
            np.sqrt(np.mean(error ** 2)),

        "mean_abs_error_pct":
            df["abs_error_pct"].mean(),

        "median_abs_error_pct":
            df["abs_error_pct"].median(),

        "max_abs_error_pct":
            df["abs_error_pct"].max(),
    }


summary_df = pd.DataFrame([
    calculate_summary(
        fixed_df,
        "Fixed effects"
    ),
    calculate_summary(
        variance_df,
        "Variance components"
    ),
])


#%%
# ============================================================
# Display summary
# ============================================================

print("\n" + "=" * 100)
print("SUMMARY")
print("=" * 100)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


#%%
# ============================================================
# Save results
# ============================================================

fixed_output = f"{output_prefix}_fixed.csv"
variance_output = f"{output_prefix}_variance.csv"
summary_output = f"{output_prefix}_summary.csv"

fixed_df.to_csv(
    fixed_output,
    index=False
)

variance_df.to_csv(
    variance_output,
    index=False
)

summary_df.to_csv(
    summary_output,
    index=False
)

print("\nFiles saved:")
print(f"  {fixed_output}")
print(f"  {variance_output}")
print(f"  {summary_output}")


#%%
# ============================================================
# Optional: sort parameters by largest percentage error
# ============================================================

fixed_largest_errors = (
    fixed_df
    .sort_values("abs_error_pct", ascending=False)
    [
        [
            "parameter",
            "true",
            "estimated",
            "error",
            "error_pct",
            "abs_error_pct",
        ]
    ]
)

variance_largest_errors = (
    variance_df
    .sort_values("abs_error_pct", ascending=False)
    [
        [
            "parameter",
            "true",
            "estimated",
            "error",
            "error_pct",
            "abs_error_pct",
        ]
    ]
)


#%%
# Show largest errors

print("\n" + "=" * 100)
print("FIXED EFFECTS - LARGEST PERCENTAGE ERRORS")
print("=" * 100)

print(
    fixed_largest_errors.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n" + "=" * 100)
print("VARIANCE COMPONENTS - LARGEST PERCENTAGE ERRORS")
print("=" * 100)

print(
    variance_largest_errors.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


#%%
# ============================================================
# Maximum percentage error
# ============================================================

max_fixed_error_pct = fixed_df["abs_error_pct"].max()
max_variance_error_pct = variance_df["abs_error_pct"].max()

print("\n" + "=" * 100)
print("MAXIMUM PERCENTAGE ERROR")
print("=" * 100)

print(
    f"Fixed effects      : {max_fixed_error_pct:.4f}%"
)

print(
    f"Random effects     : {max_variance_error_pct:.4f}%"
)


# Get the corresponding parameters

max_fixed_row = fixed_df.loc[
    fixed_df["abs_error_pct"].idxmax()
]

max_variance_row = variance_df.loc[
    variance_df["abs_error_pct"].idxmax()
]

print("\nLargest fixed-effect error:")
print(
    f"  {max_fixed_row['parameter']}: "
    f"{max_fixed_row['abs_error_pct']:.4f}% "
    f"(true={max_fixed_row['true']:.4f}, "
    f"estimated={max_fixed_row['estimated']:.4f})"
)

print("\nLargest variance-component error:")
print(
    f"  {max_variance_row['parameter']}: "
    f"{max_variance_row['abs_error_pct']:.4f}% "
    f"(true={max_variance_row['true']:.4f}, "
    f"estimated={max_variance_row['estimated']:.4f})"
)
