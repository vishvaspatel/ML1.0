
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PowerTransformer

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Feature Scaling and Transformation Lab",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Feature Scaling & Transformation Lab")

st.write(
    "Understand the difference between feature scaling "
    "and feature transformation using house data."
)

st.divider()


# ==========================================
# 1. GENERATE RIGHT-SKEWED DATA
# ==========================================

def generate_data():

    np.random.seed(None)

    n = 100

    # Right-skewed house area
    area = np.random.lognormal(
        mean=7.0,
        sigma=0.65,
        size=n
    ).astype(int)

    # Right-skewed bedroom distribution
    bedrooms = np.random.choice(
        [1, 2, 3, 4, 5, 6, 7],
        size=n,
        p=[0.35, 0.30, 0.18, 0.09, 0.05, 0.02, 0.01]
    )

    return pd.DataFrame({
        "Area": area,
        "Bedrooms": bedrooms
    })


if "house_data" not in st.session_state:
    st.session_state.house_data = generate_data()


# ==========================================
# 2. EDITABLE DATASET
# ==========================================

st.subheader("1. House Dataset")

st.write("Edit values, add rows, or delete rows.")

edited_data = st.data_editor(
    st.session_state.house_data,
    num_rows="dynamic",
    use_container_width=True,
    key="house_editor"
)

col1, col2 = st.columns(2)

with col1:
    draw = st.button(
        "📊 Draw Graphs",
        type="primary",
        use_container_width=True
    )

with col2:
    reset = st.button(
        "🔄 Generate New Random Data",
        use_container_width=True
    )

if reset:
    st.session_state.house_data = generate_data()
    st.session_state.pop("plotted_data", None)
    st.rerun()


# ==========================================
# 3. VALIDATE DATA
# ==========================================

if draw:

    try:
        clean_data = edited_data[["Area", "Bedrooms"]].apply(
            pd.to_numeric,
            errors="raise"
        )

        if len(clean_data) < 3:
            st.error("Please enter at least 3 rows.")

        elif not np.isfinite(clean_data.to_numpy()).all():
            st.error("Please enter valid finite numbers.")

        elif (clean_data < 0).any().any():
            st.error("Values cannot be negative.")

        elif (clean_data.nunique() < 2).any():
            st.error("Each feature needs at least two unique values.")

        else:
            st.session_state.plotted_data = clean_data.copy()

    except (ValueError, TypeError):
        st.error("Please enter numeric values only.")


# ==========================================
# 4. SCALING AND TRANSFORMATIONS
# ==========================================

if "plotted_data" in st.session_state:

    data = st.session_state.plotted_data

    # --------------------------------------
    # A. STANDARDIZATION
    # --------------------------------------

    mean = data.mean()
    std = data.std(ddof=0)

    standardized = (data - mean) / std

    # --------------------------------------
    # B. MIN-MAX NORMALIZATION
    # --------------------------------------

    min_values = data.min()
    max_values = data.max()

    normalized = (
        (data - min_values) /
        (max_values - min_values)
    )

    # --------------------------------------
    # C. LOG TRANSFORMATION
    # --------------------------------------

    log_transformed = np.log1p(data)

    # --------------------------------------
    # D. YEO-JOHNSON TRANSFORMATION
    # --------------------------------------

    power_transformer = PowerTransformer(
        method="yeo-johnson",
        standardize=False
    )

    yeo_johnson = pd.DataFrame(
        power_transformer.fit_transform(data),
        columns=data.columns,
        index=data.index
    )

    # ======================================
    # 5. DISTRIBUTION VISUALIZATION
    # ======================================

    st.divider()

    st.subheader("2. Distribution Comparison")

    st.write(
        "Observe how scaling preserves distribution shape, "
        "while transformations can change it."
    )

    datasets = [
        (data, "1. Original Data"),
        (standardized, "2. Standardization"),
        (normalized, "3. Min-Max Normalization"),
        (log_transformed, "4. Log Transformation"),
        (yeo_johnson, "5. Yeo-Johnson Transformation")
    ]

    features = ["Area", "Bedrooms"]

    fig, axes = plt.subplots(
        5, 2,
        figsize=(15, 19)
    )

    for row, (df, title) in enumerate(datasets):

        for col, feature in enumerate(features):

            ax = axes[row, col]

            values = df[feature]

            # KDE: Actual estimated distribution
            values.plot(
                kind="kde",
                ax=ax,
                linewidth=2,
                label="Distribution"
            )

            # Mean reference line
            ax.axvline(
                values.mean(),
                linestyle="--",
                label=f"Mean = {values.mean():.2f}"
            )

            ax.set_title(
                f"{title} - {feature}\n"
                f"Mean: {values.mean():.2f} | "
                f"SD: {values.std(ddof=0):.2f}"
            )

            ax.set_xlabel(feature)
            ax.set_ylabel("Density")

            ax.legend()
            ax.grid(alpha=0.3)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # ======================================
    # 6. STATISTICAL COMPARISON
    # ======================================

    st.divider()

    st.subheader("3. Statistical Comparison")

    for df, title in datasets:

        with st.expander(title):

            stats = df.describe().loc[
                ["mean", "std", "min", "max"]
            ]

            st.dataframe(
                stats.round(3),
                use_container_width=True
            )

    # ======================================
    # 7. SKEWNESS COMPARISON
    # ======================================

    st.divider()

    st.subheader("4. Compare Skewness")

    skewness = pd.DataFrame({
        title: df.skew()
        for df, title in datasets
    }).T

    skewness.columns = ["Area Skewness", "Bedrooms Skewness"]

    st.dataframe(
        skewness.round(3),
        use_container_width=True
    )

    st.write("""
    **How to interpret skewness:**

    - Skewness near 0: Approximately symmetric distribution.
    - Positive skewness: Long tail towards the right.
    - Negative skewness: Long tail towards the left.
    """)

    # ======================================
    # 8. TRANSFORMED DATA
    # ======================================

    st.divider()

    st.subheader("5. Compare Actual Values")

    selected_feature = st.selectbox(
        "Select Feature",
        ["Area", "Bedrooms"]
    )

    comparison = pd.DataFrame({
        "Original": data[selected_feature],
        "Standardized": standardized[selected_feature],
        "Normalized": normalized[selected_feature],
        "Log": log_transformed[selected_feature],
        "Yeo-Johnson": yeo_johnson[selected_feature]
    })

    st.dataframe(
        comparison.round(3),
        use_container_width=True
    )

    # ======================================
    # 9. LEARNING SUMMARY
    # ======================================

    st.divider()

    st.subheader("6. What Did We Learn?")

    st.markdown("""
    | Technique | Changes Scale | Changes Shape |
    |---|---|---|
    | Standardization | Yes | No |
    | Normalization | Yes | No |
    | Log Transformation | Yes | Yes |
    | Yeo-Johnson | Yes | Yes |

    **Standardization:**

    Mean becomes 0 and standard deviation becomes 1.

    **Normalization:**

    Values are mapped between 0 and 1.

    **Log Transformation:**

    Compresses large values and can reduce right skewness.

    **Yeo-Johnson Transformation:**

    Automatically estimates a power transformation to make
    the distribution more symmetric. It also supports zero
    and negative values.
    """)

else:

    st.info(
        "Edit the dataset and click Draw Graphs to visualize "
        "scaling and transformation."
    )
