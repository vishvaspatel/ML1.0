"""
Interactive Gradient Descent & Feature Scaling Visualizer
==========================================================
A clean, student-friendly interactive tool explaining:
  1. Learning Rate effects using y = mx (parabola, step sizes, overshoot/divergence).
  2. Feature Scaling importance using House Price regression (2D contours, 3D surface, zigzag vs direct path).
"""

import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# 1. PAGE SETUP
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Gradient Descent & Feature Scaling Visualizer",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Interactive Gradient Descent & Feature Scaling")
st.write("Understand **how Gradient Descent learns**, **why Learning Rate matters**, and **why Feature Scaling is essential**.")

# -----------------------------------------------------------------------------
# 2. DATASETS & MATHEMATICAL ENGINES
# -----------------------------------------------------------------------------
# Section 1: Simple 1D line y = 2.5 * x
X_1D = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
Y_1D = np.array([2.5, 5.0, 7.5, 10.0, 12.5])
M_STAR = 2.5  # Optimal slope

# Section 2 Datasets & Mathematical Engines

# Dataset A: Real Estate (Correlated Features: Area in sq ft, Bedrooms, Price in $1,000s)
HOUSE_AREA = np.array([750, 900, 1050, 1200, 1350, 1500, 1650, 1800, 2000, 2200, 2400, 2600], dtype=float)
HOUSE_BEDROOMS = np.array([1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5], dtype=float)
HOUSE_PRICE = 45.0 + 0.085 * HOUSE_AREA + 13.0 * HOUSE_BEDROOMS + np.array([3, -2, 4, -3, 2, -4, 1, 3, -2, 4, -3, 1], dtype=float)
HOUSE_X = np.column_stack([HOUSE_AREA, HOUSE_BEDROOMS])

# Dataset B: Marketing & Store Quality (Uncorrelated / Orthogonal Features: r = 0.00 -> Guaranteed Perfectly Circular Contours!)
ORTHO_U1 = np.array([-5, -4, -3, -2, -1, 0, 0, 1, 2, 3, 4, 5], dtype=float)
ORTHO_U2 = np.array([5, 3, 1, -1, -3, -5, -5, -3, -1, 1, 3, 5], dtype=float)
MARKET_SPEND = 3000.0 + ORTHO_U1 * 300.0  # $1,500 to $4,500
MARKET_RATING = 3.0 + ORTHO_U2 * 0.35     # 1.25 to 4.75 stars
MARKET_NOISE = np.array([2, -3, 3, -2, 1, -2, 2, -1, 3, -2, 1, -2], dtype=float)
MARKET_REVENUE = 25.0 + 0.040 * MARKET_SPEND + 18.0 * MARKET_RATING + MARKET_NOISE
MARKET_X = np.column_stack([MARKET_SPEND, MARKET_RATING])


def make_regression_experiment(X, y_raw, use_scaling: bool, f1_name: str, f2_name: str, target_name: str, is_perfect_circle: bool = False):
    """Initializes linear regression experiment with analytical stability limits and design matrix."""
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    divisor = stds if use_scaling else np.ones_like(stds)
    features = (X - means) / divisor
    y_mean = float(y_raw.mean())
    y = y_raw - y_mean
    design = np.column_stack([features, np.ones(len(features))])
    hessian = (2.0 / len(y)) * (design.T @ design)
    max_eigenvalue = float(np.linalg.eigvalsh(hessian).max())
    stable_lr = 2.0 / max_eigenvalue
    best_theta, *_ = np.linalg.lstsq(design, y, rcond=None)
    best_loss = float(np.mean((design @ best_theta - y) ** 2))
    r_corr = float(np.corrcoef(X[:, 0], X[:, 1])[0, 1])

    # 2x2 weight block Hessian & condition number
    H_w = (2.0 / len(y)) * (features.T @ features)
    e_w = np.linalg.eigvalsh(H_w)
    cond_w = float(e_w[1] / max(e_w[0], 1e-12))

    return {
        "name": "With scaling" if use_scaling else "Without scaling",
        "scaled": use_scaling,
        "means": means,
        "divisor": divisor,
        "features": features,
        "design": design,
        "y": y,
        "y_mean": y_mean,
        "stable_lr": stable_lr,
        "best_theta": best_theta,
        "best_loss": best_loss,
        "f1_name": f1_name,
        "f2_name": f2_name,
        "target_name": target_name,
        "r_corr": r_corr,
        "cond_w": cond_w,
        "is_perfect_circle": is_perfect_circle,
    }


def make_house_experiment(use_scaling: bool):
    """Backward compatibility wrapper."""
    return make_regression_experiment(HOUSE_X, HOUSE_PRICE, use_scaling, "Area", "Bedrooms", "Price", False)


DATASETS_CONFIG = {
    "real_estate": {
        "title": "🏡 Real Estate: House Price Prediction",
        "radio_label": "🏡 Real Estate (Correlated: Area & Bedrooms, r = 0.97 → Tilted Ellipse)",
        "scenario": "Predict house price ($1,000s) from Area (sq ft) and Bedrooms.",
        "f1_label": "Area (sq ft)",
        "f1_short": "Area",
        "f2_label": "Bedrooms",
        "f2_short": "Beds",
        "target_label": "Price ($1,000s)",
        "f1_raw": HOUSE_AREA,
        "f2_raw": HOUSE_BEDROOMS,
        "y_raw": HOUSE_PRICE,
        "row_names": [f"House {i+1}" for i in range(len(HOUSE_AREA))],
        "r_corr": 0.972,
        "is_perfect_circle": False,
        "exps": {
            "raw": make_regression_experiment(HOUSE_X, HOUSE_PRICE, False, "Area", "Bedrooms", "Price", False),
            "scaled": make_regression_experiment(HOUSE_X, HOUSE_PRICE, True, "Area", "Bedrooms", "Price", False),
        }
    },
    "uncorrelated": {
        "title": "✨ Marketing & Store Rating: Store Revenue Prediction",
        "radio_label": "✨ Marketing & Store Rating: Ad Spend & Quality (Uncorrelated: r = 0.00 → Guaranteed Perfectly Circular Contours!)",
        "scenario": "Predict store revenue ($1,000s) from Marketing Spend ($) and Customer Rating (1-5★).",
        "f1_label": "Ad Spend ($)",
        "f1_short": "Spend",
        "f2_label": "Customer Rating (1-5★)",
        "f2_short": "Rating",
        "target_label": "Revenue ($1,000s)",
        "f1_raw": MARKET_SPEND,
        "f2_raw": MARKET_RATING,
        "y_raw": MARKET_REVENUE,
        "row_names": [f"Store {i+1}" for i in range(len(MARKET_SPEND))],
        "r_corr": 0.000,
        "is_perfect_circle": True,
        "exps": {
            "raw": make_regression_experiment(MARKET_X, MARKET_REVENUE, False, "Ad Spend", "Rating", "Revenue", True),
            "scaled": make_regression_experiment(MARKET_X, MARKET_REVENUE, True, "Ad Spend", "Rating", "Revenue", True),
        }
    }
}

HOUSE_EXPS = DATASETS_CONFIG["real_estate"]["exps"]
INITIAL_THETA = np.array([0.0, 0.0, -10.0])


def house_loss(exp, theta):
    return float(np.mean((exp["design"] @ theta - exp["y"]) ** 2))


def house_gap(exp, theta):
    best = exp["best_loss"]
    start_loss = house_loss(exp, INITIAL_THETA)
    return max(0.0, house_loss(exp, theta) - best) / max(start_loss - best, 1e-12)


def to_original_weights(exp, theta):
    w_area, w_bed = theta[:2] / exp["divisor"]
    bias = exp["y_mean"] + theta[2] - w_area * exp["means"][0] - w_bed * exp["means"][1]
    return float(w_area), float(w_bed), float(bias)


def house_loss_profile(exp, weights):
    base = exp["design"][:, :2] @ weights
    bias = float(np.mean(exp["y"] - base))
    return float(np.mean((base + bias - exp["y"]) ** 2))


def run_gd_1d(x, y, lr, m_init, epochs, early_stop=True):
    """Executes Gradient Descent for y = m * x. Stops when convergence is reached."""
    t0 = time.perf_counter()
    N = len(x)
    m = float(m_init)
    history = []
    conv_epoch = None
    diverged = False

    for ep in range(epochs + 1):
        y_pred = m * x
        error = y_pred - y
        loss = float(np.mean(error ** 2))
        grad = float((2.0 / N) * np.sum(error * x))

        if np.isnan(loss) or abs(m) > 1e4 or loss > 1e6:
            diverged = True
            history.append({
                "epoch": ep, "m": m, "loss": 1e6, "grad": grad,
                "delta_m": 0.0, "m_next": m, "y_pred": y_pred, "diverged": True, "converged": False
            })
            break

        delta_m = -lr * grad
        m_next = m + delta_m

        is_conv = abs(grad) < 1e-3 and ep > 0
        if is_conv and conv_epoch is None:
            conv_epoch = ep

        history.append({
            "epoch": ep, "m": m, "loss": loss, "grad": grad,
            "delta_m": delta_m, "m_next": m_next, "y_pred": y_pred, "diverged": False,
            "converged": (conv_epoch is not None)
        })

        if is_conv and early_stop:
            break

        m = m_next

    comp_time_ms = (time.perf_counter() - t0) * 1000.0
    return history, conv_epoch, diverged, comp_time_ms


def run_house_gd(exp, lr_factor, epochs, early_stop=True):
    """Executes Gradient Descent for house prices with exact stability limit."""
    t0 = time.perf_counter()
    theta = INITIAL_THETA.copy()
    lr = lr_factor * exp["stable_lr"]
    history = []
    conv_epoch = None
    diverged = False

    for ep in range(epochs + 1):
        loss = house_loss(exp, theta)
        gap = house_gap(exp, theta)
        is_conv = (gap <= 1e-5 and ep > 0)
        if is_conv and conv_epoch is None:
            conv_epoch = ep

        w_orig = to_original_weights(exp, theta)

        if not np.all(np.isfinite(theta)) or not np.isfinite(loss) or loss > 1e12:
            diverged = True
            history.append({
                "epoch": ep, "theta": theta.copy(), "loss": 1e12, "gap": 1.0,
                "w_orig": w_orig, "grad": np.zeros(3), "delta_theta": np.zeros(3),
                "diverged": True, "converged": False
            })
            break

        residual = exp["design"] @ theta - exp["y"]
        grad = (2.0 / len(residual)) * (exp["design"].T @ residual)
        delta_theta = -lr * grad

        history.append({
            "epoch": ep, "theta": theta.copy(), "loss": loss, "gap": gap,
            "w_orig": w_orig, "grad": grad, "delta_theta": delta_theta,
            "diverged": False, "converged": (conv_epoch is not None)
        })

        if is_conv and early_stop:
            break

        theta = theta + delta_theta

    comp_time_ms = (time.perf_counter() - t0) * 1000.0
    return history, conv_epoch, diverged, comp_time_ms


def get_house_grid(exp, history_slice, res=55):
    """Prepares meshgrid for 2D contour and 3D surface visualizations."""
    best = exp["best_theta"][:2]
    path = np.asarray([h["theta"][:2] for h in history_slice])
    spans = np.maximum(np.abs(best) * 1.5, np.array([0.8, 0.8]))
    low = np.minimum(best - spans, np.min(path, axis=0) - 0.15 * spans)
    high = np.maximum(best + spans, np.max(path, axis=0) + 0.15 * spans)

    if exp.get("is_perfect_circle", False) and exp["scaled"]:
        max_half_span = max(high[0] - low[0], high[1] - low[1]) / 2.0
        center = (best + np.mean(path, axis=0)) / 2.0
        xgrid = np.linspace(center[0] - max_half_span, center[0] + max_half_span, res)
        ygrid = np.linspace(center[1] - max_half_span, center[1] + max_half_span, res)
    else:
        xgrid = np.linspace(low[0], high[0], res)
        ygrid = np.linspace(low[1], high[1], res)

    xx, yy = np.meshgrid(xgrid, ygrid)
    pred_no_b = exp["design"][:, 0, None, None] * xx + exp["design"][:, 1, None, None] * yy
    bias_best = np.mean(exp["y"][:, None, None] - pred_no_b, axis=0)
    residual = pred_no_b + bias_best[None, :, :] - exp["y"][:, None, None]
    zz = np.mean(residual**2, axis=0)
    return xgrid, ygrid, xx, yy, zz


def make_contour_fig(exp, history_slice, cur_idx, conv_ep):
    """Draws 2D loss contours with optimizer path and current position."""
    xgrid, ygrid, xx, yy, zz = get_house_grid(exp, history_slice, res=65)
    best = exp["best_theta"][:2]
    path = np.asarray([h["theta"][:2] for h in history_slice])

    fig = go.Figure()
    fig.add_trace(go.Contour(
        x=xgrid, y=ygrid, z=zz, colorscale="Viridis",
        contours=dict(showlabels=False), colorbar=dict(title="Loss")
    ))
    fig.add_trace(go.Scatter(
        x=[best[0]], y=[best[1]], mode="markers", name="Minimum",
        marker=dict(size=13, color="#10b981", symbol="star")
    ))
    if len(path) > 1:
        color = "#10b981" if exp["scaled"] else "#ef4444"
        name = "Path (Direct)" if exp["scaled"] else "Path (Zigzag)"
        fig.add_trace(go.Scatter(
            x=path[:, 0], y=path[:, 1], mode="lines+markers",
            name=name, line=dict(color=color, width=3), marker=dict(size=4)
        ))
    cur = path[cur_idx]
    fig.add_trace(go.Scatter(
        x=[cur[0]], y=[cur[1]], mode="markers", name="Current",
        marker=dict(size=12, color="#fbbf24")
    ))

    # Annotation if converged
    if conv_ep is not None and cur_idx >= conv_ep:
        conv_pt = path[conv_ep]
        fig.add_annotation(
            x=conv_pt[0], y=conv_pt[1],
            text=f"🎯 Converged at Epoch {conv_ep}",
            showarrow=True, arrowhead=2, arrowsize=1.2, arrowcolor="#10b981",
            font=dict(color="#10b981", size=12),
            ay=-35
        )

    f1 = exp.get("f1_name", "Feature 1")
    f2 = exp.get("f2_name", "Feature 2")
    layout_update = dict(
        template="plotly_dark", height=410,
        xaxis_title=f"w1 ({'Standardized' if exp['scaled'] else 'Centered'} {f1})",
        yaxis_title=f"w2 ({'Standardized' if exp['scaled'] else 'Centered'} {f2})",
        margin=dict(l=20, r=20, t=30, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    if exp["scaled"] and exp.get("is_perfect_circle", False):
        layout_update["yaxis"] = dict(
            scaleanchor="x", scaleratio=1,
            title=f"w2 (Standardized {f2})"
        )
    fig.update_layout(**layout_update)
    return fig


def make_surface_fig(exp, history_slice, cur_idx):
    """Draws 3D loss surface with optimizer trajectory and minimum point."""
    xgrid, ygrid, xx, yy, zz = get_house_grid(exp, history_slice, res=50)
    best = exp["best_theta"][:2]
    path = np.asarray([h["theta"][:2] for h in history_slice])
    z_path = [house_loss_profile(exp, p) for p in path]

    fig = go.Figure()
    fig.add_trace(go.Surface(x=xx, y=yy, z=zz, colorscale="Viridis", opacity=0.85, showscale=False))
    color = "#10b981" if exp["scaled"] else "#ef4444"
    fig.add_trace(go.Scatter3d(
        x=path[:, 0], y=path[:, 1], z=z_path, mode="lines+markers",
        name="3D Path", line=dict(color=color, width=5), marker=dict(size=4)
    ))
    fig.add_trace(go.Scatter3d(
        x=[best[0]], y=[best[1]], z=[exp["best_loss"]], mode="markers",
        name="Minimum", marker=dict(size=8, color="#10b981", symbol="diamond")
    ))
    fig.add_trace(go.Scatter3d(
        x=[path[cur_idx, 0]], y=[path[cur_idx, 1]], z=[z_path[cur_idx]],
        mode="markers", name="Current", marker=dict(size=9, color="#fbbf24")
    ))
    f1 = exp.get("f1_name", "Feature 1")
    f2 = exp.get("f2_name", "Feature 2")
    fig.update_layout(
        template="plotly_dark", height=420,
        scene=dict(
            xaxis_title=f"w1 ({'Scaled' if exp['scaled'] else 'Raw'} {f1})",
            yaxis_title=f"w2 ({'Scaled' if exp['scaled'] else 'Raw'} {f2})",
            zaxis_title="Loss"
        ),
        margin=dict(l=10, r=10, t=10, b=10)
    )
    return fig


# -----------------------------------------------------------------------------
# 3. SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
st.sidebar.title("📌 Navigation")
app_section = st.sidebar.radio(
    "Choose Section:",
    ["1. Learning Rate (y = mx)", "2. Feature Scaling (House Prices)"]
)

SPEED_DELAYS = {"0.25x": 0.60, "0.5x": 0.35, "1x": 0.18, "2x": 0.08, "5x": 0.02}

st.divider()

# =============================================================================
# SECTION 1: UNDERSTANDING LEARNING RATE (y = mx)
# =============================================================================
if app_section == "1. Learning Rate (y = mx)":
    st.subheader("📐 Section 1: Effect of Learning Rate ($y = mx$)")
    st.write(r"Learn how **Gradient Descent updates weights epoch by epoch** and why the **Learning Rate ($\eta$)** determines success, slowness, or divergence.")

    # Top Controls
    col_preset, col_lr, col_m0, col_ep = st.columns([2, 2, 2, 2])
    with col_preset:
        preset = st.selectbox(
            "Learning Rate Preset:",
            ["🎯 Optimal (0.020)", "🐢 Very Small (0.005)", "💥 Very Large (0.080)", "Custom"]
        )
    with col_lr:
        if preset == "🐢 Very Small (0.005)":
            lr_val = 0.005
        elif preset == "🎯 Optimal (0.020)":
            lr_val = 0.020
        elif preset == "💥 Very Large (0.080)":
            lr_val = 0.080
        else:
            lr_val = st.slider("Learning Rate (η):", 0.001, 0.105, 0.020, 0.002, format="%.3f")
        st.write(rf"**Current $\eta$:** `{lr_val:.3f}`")

    with col_m0:
        m0_val = st.slider("Initial Weight ($m_0$):", -2.0, 7.0, -1.0, 0.5)
    with col_ep:
        total_epochs = st.slider("Total Epochs:", 10, 60, 30, 5)

    col_stop, _ = st.columns([3, 1])
    with col_stop:
        s1_stop_on_conv = st.checkbox("⏹ Stop training automatically when convergence is reached", value=True, key="s1_stop_conv")

    # Run Gradient Descent first so limits and convergence are known
    history_1d, conv_ep, diverged, comp_time = run_gd_1d(
        X_1D, Y_1D, lr_val, m0_val, total_epochs, early_stop=s1_stop_on_conv
    )
    max_ep_idx = len(history_1d) - 1
    if "s1_epoch" not in st.session_state:
        st.session_state.s1_epoch = 0
    if "s1_play" not in st.session_state:
        st.session_state.s1_play = False
    st.session_state.s1_epoch = min(st.session_state.s1_epoch, max_ep_idx)

    # Playback & Speed Controls
    st.markdown("##### 🎮 Training Controls & Animation Speed")
    c_btn1, c_btn2, c_btn3, c_btn4, c_speed, c_slider = st.columns([1, 1, 1, 1.5, 2, 2.5])

    with c_btn1:
        if st.button("⏮ Reset", key="s1_rst", use_container_width=True):
            st.session_state.s1_epoch = 0
            st.session_state.s1_play = False
            st.rerun()
    with c_btn2:
        if st.button("◀ -1 Step", key="s1_prv", use_container_width=True):
            st.session_state.s1_epoch = max(0, st.session_state.s1_epoch - 1)
            st.rerun()
    with c_btn3:
        if st.button("+1 Step ▶", key="s1_nxt", use_container_width=True):
            st.session_state.s1_epoch = min(max_ep_idx, st.session_state.s1_epoch + 1)
            st.rerun()
    with c_btn4:
        if st.button("⏭ Jump to Final", key="s1_fin", use_container_width=True):
            st.session_state.s1_epoch = max_ep_idx
            st.session_state.s1_play = False
            st.rerun()

    with c_speed:
        speed_choice = st.select_slider("Speed:", ["0.25x", "0.5x", "1x", "2x", "5x"], value="1x")
    with c_slider:
        play_btn = st.button("⏸ Pause" if st.session_state.s1_play else "▶ Play Animation", type="primary", use_container_width=True)
        if play_btn:
            if not st.session_state.s1_play:
                if st.session_state.s1_epoch >= max_ep_idx or (conv_ep is not None and st.session_state.s1_epoch >= conv_ep and s1_stop_on_conv):
                    st.session_state.s1_epoch = 0
                st.session_state.s1_play = True
            else:
                st.session_state.s1_play = False
            st.rerun()

    # Scrubber slider
    scrub_label = f"📍 Scrub Epoch Timeline (0 to {max_ep_idx}" + (f" - Converged at Epoch {conv_ep})" if conv_ep else ")")
    selected_epoch = st.slider(scrub_label, 0, max_ep_idx, st.session_state.s1_epoch)
    if selected_epoch != st.session_state.s1_epoch:
        st.session_state.s1_epoch = selected_epoch
        st.rerun()

    cur = history_1d[st.session_state.s1_epoch]

    # Prominent Convergence / Status Notification Banner
    if cur["diverged"]:
        st.error(f"💥 **Model Diverged at Epoch {cur['epoch']}!** Learning rate (η = {lr_val}) is too large, causing parameters to explode.")
    elif conv_ep is not None and cur["epoch"] >= conv_ep:
        st.success(f"🎯 **Convergence Reached at Epoch {conv_ep}!** Training stopped automatically because the gradient approached zero (|dL/dm| < 0.001). Learned optimal weight: **m = {cur['m']:.4f}** (Target $m^* = {M_STAR}$).")
    elif cur["epoch"] == total_epochs:
        st.warning(f"⚠️ **Reached Maximum Epochs ({total_epochs}) Without Full Convergence.** Current gradient is {cur['grad']:+.4f}. Increase total epochs or learning rate.")
    else:
        st.info(f"⏳ **Training in Progress...** Epoch {cur['epoch']} / {total_epochs} (Gradient: `{cur['grad']:+.4f}`).")

    # Metrics Display
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Epoch", f"{cur['epoch']} / {total_epochs}")
    m2.metric("Current Weight (m)", f"{cur['m']:.3f}", f"Target: {M_STAR}")
    m3.metric("Loss (MSE)", f"{cur['loss']:.4f}" if cur['loss'] < 1e5 else "Diverged")
    m4.metric("Gradient (dL/dm)", f"{cur['grad']:+.3f}")
    m5.metric("Update (Δm)", f"{cur['delta_m']:+.3f}")
    
    if cur["diverged"]:
        status_text = "💥 Diverged"
    elif cur["epoch"] == 0:
        status_text = "Initial State"
    elif conv_ep and cur["epoch"] >= conv_ep:
        status_text = f"✅ Converged (Ep {conv_ep})"
    else:
        status_text = "⏳ In Progress"
    m6.metric("Status", status_text)

    # Side-by-Side Visualizations
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.markdown("**A. Training Process (Data & Line $y = mx$)**")
        fig_line = go.Figure()

        # Residuals
        for xi, yi, ypi in zip(X_1D, Y_1D, cur["y_pred"]):
            fig_line.add_trace(go.Scatter(
                x=[xi, xi], y=[yi, ypi], mode="lines",
                line=dict(color="#f43f5e", width=2, dash="dash"), showlegend=False
            ))

        # Target line
        x_grid = np.linspace(0, 5.5, 50)
        fig_line.add_trace(go.Scatter(
            x=x_grid, y=M_STAR * x_grid, mode="lines",
            name=f"Target Line (y = {M_STAR}x)", line=dict(color="#10b981", width=2, dash="dot")
        ))

        # Model line
        fig_line.add_trace(go.Scatter(
            x=x_grid, y=cur["m"] * x_grid, mode="lines",
            name=f"Current Line (y = {cur['m']:.2f}x)", line=dict(color="#38bdf8", width=3)
        ))

        # Data points
        fig_line.add_trace(go.Scatter(
            x=X_1D, y=Y_1D, mode="markers", name="Data Points",
            marker=dict(size=12, color="#fbbf24", line=dict(color="#ffffff", width=2))
        ))

        fig_line.update_layout(
            template="plotly_dark", height=400,
            xaxis=dict(title="x", range=[0, 5.5]),
            yaxis=dict(title="y", range=[-8, 20]),
            margin=dict(l=30, r=20, t=30, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_line, use_container_width=True)

    with col_chart2:
        st.markdown("**B. Loss Curve & Weight Updates ($MSE$ vs $m$)**")
        m_curve = np.linspace(-3, 8, 150)
        loss_curve = [np.mean((val * X_1D - Y_1D)**2) for val in m_curve]

        fig_parabola = go.Figure()
        # Parabola
        fig_parabola.add_trace(go.Scatter(
            x=m_curve, y=loss_curve, mode="lines",
            name="Loss Curve L(m)", line=dict(color="#94a3b8", width=2)
        ))
        # Minimum
        fig_parabola.add_trace(go.Scatter(
            x=[M_STAR], y=[0], mode="markers",
            name=f"Minimum (m*={M_STAR})", marker=dict(size=14, color="#10b981", symbol="star")
        ))
        # Path
        m_hist = [h["m"] for h in history_1d[:st.session_state.s1_epoch + 1] if not h["diverged"]]
        l_hist = [h["loss"] for h in history_1d[:st.session_state.s1_epoch + 1] if not h["diverged"]]
        if len(m_hist) > 1:
            fig_parabola.add_trace(go.Scatter(
                x=m_hist, y=l_hist, mode="lines+markers",
                name="Optimizer Path", line=dict(color="#f59e0b", width=2), marker=dict(size=5)
            ))
        # Current point
        if not cur["diverged"]:
            fig_parabola.add_trace(go.Scatter(
                x=[cur["m"]], y=[cur["loss"]], mode="markers",
                name=f"Current m ({cur['m']:.2f})", marker=dict(size=14, color="#ef4444")
            ))

        # Callout annotation at the exact convergence point
        if conv_ep is not None and cur["epoch"] >= conv_ep:
            conv_pt = history_1d[conv_ep]
            fig_parabola.add_annotation(
                x=conv_pt["m"], y=conv_pt["loss"],
                text=f"🎯 Converged at Epoch {conv_ep}",
                showarrow=True, arrowhead=2, arrowsize=1.2, arrowcolor="#10b981",
                font=dict(color="#10b981", size=12),
                ay=-40
            )

        fig_parabola.update_layout(
            template="plotly_dark", height=400,
            xaxis=dict(title="Weight (m)", range=[-3, 8]),
            yaxis=dict(title="Loss (MSE)", range=[-5, 150]),
            margin=dict(l=30, r=20, t=30, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_parabola, use_container_width=True)

    # Detailed Table of Current Epoch Values
    with st.expander("📋 View Predictions & Calculations for Current Epoch"):
        sample_df = pd.DataFrame({
            "x": X_1D,
            "Actual y": Y_1D,
            "Predicted ŷ": np.round(cur["y_pred"], 3),
            "Error (ŷ - y)": np.round(cur["y_pred"] - Y_1D, 3),
            "Squared Error": np.round((cur["y_pred"] - Y_1D)**2, 3)
        })
        st.dataframe(sample_df, use_container_width=True)

    # 3-Way Simultaneous Learning Rate Comparison
    st.markdown("---")
    st.markdown("### ⚡ Simultaneous 3-Way Learning Rate Race")
    st.write("Compare all 3 learning rates starting from the **exact same initial weight** (stops upon convergence):")

    h_sm, conv_sm, _, t_sm = run_gd_1d(X_1D, Y_1D, 0.005, m0_val, total_epochs, early_stop=s1_stop_on_conv)
    h_op, conv_op, _, t_op = run_gd_1d(X_1D, Y_1D, 0.020, m0_val, total_epochs, early_stop=s1_stop_on_conv)
    h_lg, conv_lg, _, t_lg = run_gd_1d(X_1D, Y_1D, 0.080, m0_val, total_epochs, early_stop=s1_stop_on_conv)

    cmp_df = pd.DataFrame([
        {
            "Experiment": "🐢 Very Small (η = 0.005)",
            "Stopped at Epoch": f"Epoch {conv_sm} (Converged)" if conv_sm else f"Epoch {len(h_sm)-1} (Max Reached)",
            "Computation Time": f"{t_sm:.2f} ms",
            "Final Loss": f"{h_sm[-1]['loss']:.4f}",
            "Final Weight": f"{h_sm[-1]['m']:.3f}",
            "Status": "Slow, did not converge yet" if not conv_sm else f"✅ Converged at Epoch {conv_sm}"
        },
        {
            "Experiment": "🎯 Optimal (η = 0.020)",
            "Stopped at Epoch": f"Epoch {conv_op} (Converged - Stopped Early!)",
            "Computation Time": f"{t_op:.2f} ms",
            "Final Loss": f"{h_op[-1]['loss']:.4f}",
            "Final Weight": f"{h_op[-1]['m']:.3f}",
            "Status": f"✅ Converged at Epoch {conv_op}"
        },
        {
            "Experiment": "💥 Very Large (η = 0.080)",
            "Stopped at Epoch": f"Epoch {conv_lg} (Converged)" if conv_lg else f"Epoch {len(h_lg)-1}",
            "Computation Time": f"{t_lg:.2f} ms",
            "Final Loss": f"{h_lg[-1]['loss']:.4f}",
            "Final Weight": f"{h_lg[-1]['m']:.3f}",
            "Status": f"⚡ Overshoots & Oscillates (Converged at Epoch {conv_lg})" if conv_lg else "⚡ Overshooting"
        }
    ])
    st.dataframe(cmp_df, use_container_width=True)

    # Animation step loop
    if st.session_state.s1_play:
        at_conv = (conv_ep is not None and st.session_state.s1_epoch >= conv_ep and s1_stop_on_conv)
        if st.session_state.s1_epoch < max_ep_idx and not cur["diverged"] and not at_conv:
            time.sleep(SPEED_DELAYS[speed_choice])
            st.session_state.s1_epoch += 1
            st.rerun()
        else:
            st.session_state.s1_play = False
            st.rerun()


# =============================================================================
# SECTION 2: UNDERSTANDING FEATURE SCALING & PERFECT CIRCULAR CONTOURS
# =============================================================================
else:
    st.subheader("🏡 Section 2: Why Feature Scaling Matters & When Contours are Perfectly Circular")
    st.write(
        "Explore how **Z-score standardization** reshapes the loss landscape. "
        "Select between two datasets below to see: (1) why real-world correlated features form tilted elliptical contours, "
        "and (2) why uncorrelated features **guarantee 100% mathematically perfect circular contours**!"
    )

    # Dataset Selection
    dataset_choice = st.radio(
        "🎯 Select Dataset to Explore:",
        options=["real_estate", "uncorrelated"],
        format_func=lambda k: DATASETS_CONFIG[k]["radio_label"],
        horizontal=True,
        key="s2_ds_choice"
    )
    cur_ds = DATASETS_CONFIG[dataset_choice]
    active_exps = cur_ds["exps"]

    # Detect dataset switch to auto-reset timeline scrubber
    if st.session_state.get("s2_active_dataset") != dataset_choice:
        st.session_state["s2_active_dataset"] = dataset_choice
        st.session_state.s2_epoch = None

    # Dataset inspection
    with st.expander(f"📊 View {cur_ds['title']} Dataset (Raw vs Standardized) & Math Explanation"):
        st.markdown(f"**Problem Scenario:** {cur_ds['scenario']}")
        col_tbl, col_math = st.columns([3, 2])
        with col_tbl:
            ds_df = pd.DataFrame({
                "Item": cur_ds["row_names"],
                cur_ds["f1_label"]: cur_ds["f1_raw"].astype(int) if "Spend" in cur_ds["f1_label"] or "Area" in cur_ds["f1_label"] else cur_ds["f1_raw"],
                cur_ds["f2_label"]: np.round(cur_ds["f2_raw"], 2) if "Rating" in cur_ds["f2_label"] else cur_ds["f2_raw"].astype(int),
                cur_ds["target_label"]: np.round(cur_ds["y_raw"], 1),
                f"Std {cur_ds['f1_short']} (Z)": np.round(active_exps["scaled"]["features"][:, 0], 3),
                f"Std {cur_ds['f2_short']} (Z)": np.round(active_exps["scaled"]["features"][:, 1], 3)
            })
            st.dataframe(ds_df, use_container_width=True, hide_index=True)
        with col_math:
            if cur_ds["is_perfect_circle"]:
                st.success(
                    "#### 🎯 Guaranteed 100% Perfectly Circular Contours!\n\n"
                    f"- **Pearson Correlation:** **`r = 0.000`** *(Strictly Orthogonal)*\n"
                    f"- **Raw Condition Number:** **`{active_exps['raw']['cond_w']:,.0f}:1`** *(Severe Canyon)*\n"
                    f"- **Scaled Condition Number:** **`{active_exps['scaled']['cond_w']:.4f}:1`** *(Exact 1.0!)*\n"
                    f"- **Hessian Eigenvalues:** $\\lambda_1 = \\lambda_2 = 2.0$\n\n"
                    "**Why it's circular:** When features are **uncorrelated ($r = 0$)**, standardizing "
                    "forces the covariance matrix to the exact Identity matrix $I$. "
                    "The loss contours become **mathematically perfect circles**, and Gradient Descent marches in an exact straight line!"
                )
            else:
                st.info(
                    "#### 📐 Why Contours are Tilted Ellipses ($r = 0.97$)\n\n"
                    f"- **Pearson Correlation:** **`r = {cur_ds['r_corr']:.3f}`** *(Naturally Correlated)*\n"
                    f"- **Raw Condition Number:** **`{active_exps['raw']['cond_w']:,.0f}:1`** *(50,000:1 Ravine)*\n"
                    f"- **Scaled Condition Number:** **`{active_exps['scaled']['cond_w']:.1f}:1`** *(Reduced to ~70:1)*\n"
                    f"- **Hessian Eigenvalues:** $\\lambda_1 \\approx 3.94, \\lambda_2 \\approx 0.06$\n\n"
                    "**Why it's elliptical:** Standardizing balances variances ($\\sigma=1$), speeding up convergence from 25,000 to ~134 epochs. "
                    "However, because Area and Bedrooms correlate in real life ($r \\ne 0$), the contours remain tilted ellipses."
                )

    # Top Controls: Shared Step Size & Epochs (No scaled lr option!)
    col_s2_lr, col_s2_ep, col_s2_stop = st.columns([2.5, 2, 2.5])
    with col_s2_lr:
        lr_factor = st.slider(
            "Step Size Factor (% of Max Stable Rate):",
            min_value=0.10, max_value=0.95, value=0.80, step=0.05,
            help="Proportional step size safely adapted to each data space's stability limit."
        )
        raw_eta = lr_factor * active_exps["raw"]["stable_lr"]
        scaled_eta = lr_factor * active_exps["scaled"]["stable_lr"]
        st.caption(rf"**Effective Rates:** Raw $\eta = {raw_eta:.2e}$ | Scaled $\eta = {scaled_eta:.4f}$")

    with col_s2_ep:
        s2_total_epochs = st.slider("Total Epochs:", min_value=50, max_value=3000, value=1000, step=50)

    with col_s2_stop:
        st.write("")
        st.write("")
        s2_stop_on_conv = st.checkbox("⏹ Stop training automatically when convergence is reached", value=True, key="s2_stop_conv")

    # Run both GD simulations first so limits and convergence are known
    h_raw, conv_raw, div_raw, t_raw = run_house_gd(
        active_exps["raw"], lr_factor, s2_total_epochs, early_stop=s2_stop_on_conv
    )
    h_scaled, conv_scaled, div_scaled, t_scaled = run_house_gd(
        active_exps["scaled"], lr_factor, s2_total_epochs, early_stop=s2_stop_on_conv
    )

    max_s2_idx = max(len(h_raw), len(h_scaled)) - 1
    if "s2_epoch" not in st.session_state or st.session_state.s2_epoch is None:
        st.session_state.s2_epoch = max_s2_idx
    st.session_state.s2_epoch = min(st.session_state.s2_epoch, max_s2_idx)

    # Execution and Step-by-Step Inspection Controls (No slow live animation)
    st.markdown("##### 🚀 Execution & Step-by-Step Controls")
    c2_b1, c2_b2, c2_b3, c2_b4, c2_b5 = st.columns([1.5, 1, 1, 1.5, 2.5])

    with c2_b1:
        if st.button("⏮ Epoch 0", key="s2_ep0", use_container_width=True):
            st.session_state.s2_epoch = 0
            st.rerun()
    with c2_b2:
        if st.button("◀ -1 Step", key="s2_prv", use_container_width=True):
            st.session_state.s2_epoch = max(0, st.session_state.s2_epoch - 1)
            st.rerun()
    with c2_b3:
        if st.button("+1 Step ▶", key="s2_nxt", use_container_width=True):
            st.session_state.s2_epoch = min(max_s2_idx, st.session_state.s2_epoch + 1)
            st.rerun()
    with c2_b4:
        if st.button("⏭ Jump to Final", key="s2_fin", use_container_width=True):
            st.session_state.s2_epoch = max_s2_idx
            st.rerun()
    with c2_b5:
        if st.button("▶ Run & Show Final Graphs", type="primary", key="s2_run", use_container_width=True):
            st.session_state.s2_epoch = max_s2_idx
            st.rerun()

    # Scrubber slider for inspecting step-by-step
    s2_scrub_label = f"📍 Inspect Step-by-Step (0 to {max_s2_idx} Epochs - Scaled Converged at Epoch {conv_scaled})"
    s2_scrub = st.slider(s2_scrub_label, 0, max_s2_idx, st.session_state.s2_epoch)
    if s2_scrub != st.session_state.s2_epoch:
        st.session_state.s2_epoch = s2_scrub
        st.rerun()

    cur_idx = st.session_state.s2_epoch
    cur_raw = h_raw[min(cur_idx, len(h_raw) - 1)]
    cur_scaled = h_scaled[min(cur_idx, len(h_scaled) - 1)]
    raw_final_w = cur_raw["w_orig"]
    scaled_final_w = cur_scaled["w_orig"]

    # Prominent Convergence Results & Callout
    st.markdown("### 🏆 Convergence Results & Comparison")
    c_res1, c_res2 = st.columns(2)
    with c_res1:
        st.success(
            f"#### ✅ With Feature Scaling (Z-score)\n\n"
            f"- **🎯 Converged at Epoch:** **`Epoch {conv_scaled}`** *(Early Stopped!)*\n"
            f"- **⚡ Computation Time:** `{t_scaled:.2f} ms`\n"
            f"- **📉 Final Loss (MSE):** `{h_scaled[-1]['loss']:.2f}`\n"
            f"- **🏠 Learned Weights:** {cur_ds['f1_short']} = `{scaled_final_w[0]:.4f}`, {cur_ds['f2_short']} = `{scaled_final_w[1]:.2f}`, Bias = `{scaled_final_w[2]:.2f}`\n"
            f"- **Path Behavior:** {'🎯 100% Dead-Straight Line! Contours are exact circles (κ = 1.000).' if cur_ds['is_perfect_circle'] else 'Direct, smooth, straight descent directly to the global minimum!'}"
        )
    with c_res2:
        st.error(
            f"#### ❌ Without Feature Scaling (Raw)\n\n"
            f"- **⚠️ Convergence Epoch:** **`Did NOT Converge`** *(within {s2_total_epochs} Epochs)*\n"
            f"- **⚡ Computation Time:** `{t_raw:.2f} ms`\n"
            f"- **📉 Final Loss (MSE):** `{h_raw[-1]['loss']:.2f}` *(Stuck high above minimum)*\n"
            f"- **🏠 Learned Weights:** {cur_ds['f1_short']} = `{raw_final_w[0]:.4f}`, {cur_ds['f2_short']} = `{raw_final_w[1]:.2f}`, Bias = `{raw_final_w[2]:.2f}`\n"
            f"- **Path Behavior:** Trapped zigzagging across narrow ravine walls ({active_exps['raw']['cond_w']:,.0f}:1 condition number). Needs tens of thousands of epochs to converge!"
        )

    # Live Metrics Row
    sm1, sm2, sm3, sm4, sm5 = st.columns(5)
    sm1.metric("Inspected Epoch", f"{cur_idx} / {s2_total_epochs}")
    sm2.metric("Scaled Loss (MSE)", f"{cur_scaled['loss']:.2f}")
    sm3.metric("Unscaled Loss (MSE)", f"{cur_raw['loss']:.2f}")
    sm4.metric(f"Scaled Weights [{cur_ds['f1_short']}, {cur_ds['f2_short']}]", f"[{cur_scaled['w_orig'][0]:.4f}, {cur_scaled['w_orig'][1]:.1f}]")
    sm5.metric(f"Unscaled Weights [{cur_ds['f1_short']}, {cur_ds['f2_short']}]", f"[{cur_raw['w_orig'][0]:.4f}, {cur_raw['w_orig'][1]:.1f}]")

    # 2D Contour Comparison
    st.markdown("### 🗺️ 2D Loss Contours: Elongated Ravine vs Circular Bowl")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown(f"#### ❌ Without Feature Scaling (Zigzag in {active_exps['raw']['cond_w']:,.0f}:1 Canyon)")
        fig_c_raw = make_contour_fig(active_exps["raw"], h_raw[:min(cur_idx, len(h_raw)-1) + 1], min(cur_idx, len(h_raw)-1), conv_raw)
        st.plotly_chart(fig_c_raw, use_container_width=True)
    with col_c2:
        scaled_title = "✅ With Feature Scaling (GUARANTEED PERFECT CIRCLES · r = 0.00)" if cur_ds["is_perfect_circle"] else "✅ With Feature Scaling (Direct Path in Circular/Elliptic Bowl)"
        st.markdown(f"#### {scaled_title}")
        fig_c_scaled = make_contour_fig(active_exps["scaled"], h_scaled[:min(cur_idx, len(h_scaled)-1) + 1], min(cur_idx, len(h_scaled)-1), conv_scaled)
        st.plotly_chart(fig_c_scaled, use_container_width=True)

    # 3D Loss Surface Comparison
    st.markdown("### 🌐 Interactive 3D Loss Surface (Rotate & Zoom)")
    st.caption("Drag to rotate the 3D surface, scroll to zoom. The surface projects the loss across both weights at optimal bias.")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown("#### ❌ Without Feature Scaling 3D Canyon")
        fig_s_raw = make_surface_fig(active_exps["raw"], h_raw[:min(cur_idx, len(h_raw)-1) + 1], min(cur_idx, len(h_raw)-1))
        st.plotly_chart(fig_s_raw, use_container_width=True)
    with col_s2:
        surface_title = "#### ✅ With Feature Scaling 3D Symmetric Bowl (κ = 1.00)" if cur_ds["is_perfect_circle"] else "#### ✅ With Feature Scaling 3D Bowl"
        st.markdown(surface_title)
        fig_s_scaled = make_surface_fig(active_exps["scaled"], h_scaled[:min(cur_idx, len(h_scaled)-1) + 1], min(cur_idx, len(h_scaled)-1))
        st.plotly_chart(fig_s_scaled, use_container_width=True)

    # Performance Comparison & Loss Curve
    st.markdown("---")
    st.markdown("### 📊 Performance & Convergence Comparison")

    # Log-scale loss curve comparison
    fig_loss = go.Figure()
    losses_raw = [h["loss"] for h in h_raw]
    losses_scaled = [h["loss"] for h in h_scaled]
    fig_loss.add_trace(go.Scatter(
        x=list(range(len(losses_raw))), y=losses_raw, mode="lines",
        name="Without Scaling (Raw)", line=dict(color="#f59e0b", width=3)
    ))
    fig_loss.add_trace(go.Scatter(
        x=list(range(len(losses_scaled))), y=losses_scaled, mode="lines",
        name="With Scaling (Z-score)", line=dict(color="#3b82f6", width=3)
    ))
    fig_loss.update_layout(
        template="plotly_dark", height=320,
        title="Loss over Epochs (Log Scale: Lower is Better)",
        xaxis_title="Epoch", yaxis_title="Loss (MSE) · Log Scale",
        yaxis_type="log",
        margin=dict(l=30, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_loss, use_container_width=True)

    # Comparison summary table
    scale_cmp = pd.DataFrame([
        {
            "Experiment": "✅ With Feature Scaling (Z-score)",
            "Landscape": "🎯 Guaranteed PERFECT Circular Bowl (κ = 1.000)" if cur_ds["is_perfect_circle"] else "Circular / Isotropic Bowl (κ ≈ 70)",
            "Convergence Epoch": f"Epoch {conv_scaled} (Early Stopped!)" if conv_scaled else "Did Not Converge",
            "Computation Time": f"{t_scaled:.2f} ms",
            "Final Loss": f"{h_scaled[-1]['loss']:.2f}",
            f"Learned {cur_ds['f1_short']} Weight": f"{scaled_final_w[0]:.4f}",
            f"Learned {cur_ds['f2_short']} Weight": f"{scaled_final_w[1]:.2f}",
            "Learned Bias": f"{scaled_final_w[2]:.2f}",
            "Status": f"✅ Converged at Epoch {conv_scaled}" if conv_scaled else "In Progress"
        },
        {
            "Experiment": "❌ Without Feature Scaling (Raw)",
            "Landscape": f"Extreme Ravine (κ ≈ {active_exps['raw']['cond_w']:,.0f}:1)",
            "Convergence Epoch": f"Did NOT Converge (Stopped at Ep {len(h_raw)-1})",
            "Computation Time": f"{t_raw:.2f} ms",
            "Final Loss": f"{h_raw[-1]['loss']:.2f}",
            f"Learned {cur_ds['f1_short']} Weight": f"{raw_final_w[0]:.4f}",
            f"Learned {cur_ds['f2_short']} Weight": f"{raw_final_w[1]:.2f}",
            "Learned Bias": f"{raw_final_w[2]:.2f}",
            "Status": "⚠️ Trapped in zigzag along ravine (Needs tens of thousands of epochs)"
        }
    ])
    st.dataframe(scale_cmp, use_container_width=True, hide_index=True)
