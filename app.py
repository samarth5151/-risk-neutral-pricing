import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils import (
    simulate_gbm,
    compute_discounted_prices,
    black_scholes_call,
    monte_carlo_option_price,
    verify_martingale_property
)

# Page configuration
st.set_page_config(
    page_title="Risk-Neutral Option Pricing",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# FIXED Custom CSS - Theme-compatible styling
st.markdown("""
    <style>
    /* Tab styling that works in both light and dark themes */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 10px 24px;
        background-color: rgba(255, 255, 255, 0.05);
        border-radius: 5px;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(255, 255, 255, 0.1);
    }
    /* Semi-transparent card backgrounds */
    .metric-card {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    /* Ensure proper spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Title and Introduction
st.title("🎯 Risk-Neutral Pricing of an Option using the Martingale Framework")
st.markdown("""
This interactive dashboard demonstrates **risk-neutral valuation** of European call options 
using the **martingale pricing framework**. Explore how stock prices evolve under the 
risk-neutral measure and verify the fundamental martingale property.
""")

# Sidebar - Input Parameters
st.sidebar.header("📊 Simulation Parameters")

st.sidebar.subheader("Stock Parameters")
S0 = st.sidebar.number_input("Initial Stock Price (S₀)", value=100.0, min_value=1.0, step=1.0)
r = st.sidebar.slider("Risk-Free Rate (r)", min_value=0.0, max_value=0.20, value=0.05, step=0.01, format="%.2f")
sigma = st.sidebar.slider("Volatility (σ)", min_value=0.01, max_value=0.80, value=0.20, step=0.01, format="%.2f")

st.sidebar.subheader("Time Parameters")
T = st.sidebar.slider("Time Horizon (T years)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
N = st.sidebar.number_input("Time Steps", value=252, min_value=50, max_value=1000, step=50)

st.sidebar.subheader("Simulation Settings")
num_simulations = st.sidebar.number_input("Number of Simulations", value=10000, min_value=100, max_value=50000, step=1000)

st.sidebar.subheader("Option Parameters")
K = st.sidebar.number_input("Strike Price (K)", value=100.0, min_value=1.0, step=1.0)

# Add run simulation button
run_simulation = st.sidebar.button("🚀 Run Simulation", type="primary")

# Theme tip
st.sidebar.markdown("---")
st.sidebar.caption("💡 Tip: Change theme in Settings → Theme (☰ menu)")

# Main content area with tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Martingale Simulation",
    "💰 Option Pricing",
    "📚 Theory Summary",
    "📥 Download Data"
])

# Initialize session state
if 'simulation_run' not in st.session_state:
    st.session_state.simulation_run = False

if run_simulation:
    st.session_state.simulation_run = True
    
    # Run simulation
    with st.spinner("Running Monte Carlo simulation..."):
        np.random.seed(42)  # For reproducibility
        time_grid, stock_paths = simulate_gbm(S0, r, sigma, T, N, num_simulations)
        discounted_paths = compute_discounted_prices(stock_paths, r, time_grid)
        mean_discounted, std_discounted = verify_martingale_property(discounted_paths, time_grid)
        
        # Calculate option prices
        bs_price = black_scholes_call(S0, K, r, sigma, T)
        mc_price, payoffs = monte_carlo_option_price(stock_paths, K, r, T)
        
        # Store in session state
        st.session_state.update({
            'time_grid': time_grid,
            'stock_paths': stock_paths,
            'discounted_paths': discounted_paths,
            'mean_discounted': mean_discounted,
            'std_discounted': std_discounted,
            'bs_price': bs_price,
            'mc_price': mc_price,
            'payoffs': payoffs
        })

# TAB 1: Martingale Simulation
with tab1:
    st.header("Martingale Property Verification")
    
    if not st.session_state.simulation_run:
        st.info("👈 Please set parameters in the sidebar and click **Run Simulation** to start.")
    else:
        # Theory explanation
        with st.expander("📖 What is a Martingale?", expanded=False):
            st.markdown(r"""
            A **martingale** is a stochastic process where the conditional expectation of the next value, 
            given all prior information, equals the current value:
            
            $$E[X_{t+1} | \mathcal{F}_t] = X_t$$
            
            In finance, under the **risk-neutral measure**, the **discounted stock price** follows a martingale:
            
            $$\tilde{S}_t = S_t e^{-rt}$$
            
            This means: $$E[\tilde{S}_{t+1} | \mathcal{F}_t] = \tilde{S}_t$$
            
            This property is fundamental to **arbitrage-free pricing** and derivatives valuation.
            """)
        
        time_grid = st.session_state.time_grid
        stock_paths = st.session_state.stock_paths
        discounted_paths = st.session_state.discounted_paths
        mean_discounted = st.session_state.mean_discounted
        std_discounted = st.session_state.std_discounted
        
        # Display key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Initial Stock Price", f"${S0:.2f}")
        with col2:
            st.metric("Initial Discounted Price", f"${S0:.2f}")
        with col3:
            st.metric("Final Mean Discounted Price", f"${mean_discounted[-1]:.2f}")
        with col4:
            deviation = abs(mean_discounted[-1] - S0) / S0 * 100
            st.metric("Deviation from S₀", f"{deviation:.3f}%")
        
        st.markdown("---")
        
        # Plot 1: Stock Price Paths
        st.subheader("Stock Price Paths (under Risk-Neutral Measure)")
        
        fig1 = go.Figure()
        
        # Plot subset of paths for visualization
        num_display = min(100, num_simulations)
        for i in range(num_display):
            fig1.add_trace(go.Scatter(
                x=time_grid,
                y=stock_paths[i],
                mode='lines',
                line=dict(width=0.5, color='rgba(100, 149, 237, 0.3)'),
                showlegend=False,
                hoverinfo='skip'
            ))
        
        # Add mean path
        mean_path = np.mean(stock_paths, axis=0)
        fig1.add_trace(go.Scatter(
            x=time_grid,
            y=mean_path,
            mode='lines',
            line=dict(color='rgb(220, 20, 60)', width=3),
            name='Mean Path'
        ))
        
        fig1.update_layout(
            title="Simulated Stock Price Paths (GBM)",
            xaxis_title="Time (years)",
            yaxis_title="Stock Price ($)",
            hovermode='x unified',
            height=500,
            template='plotly_white'
        )
        
        st.plotly_chart(fig1, use_container_width=True)
        
        # Plot 2: Discounted Price Paths
        st.subheader("Discounted Stock Price Paths (Martingale Process)")
        
        st.markdown(r"""
        The discounted price is calculated as: $$\tilde{S}_t = S_t e^{-rt}$$
        
        **Key Observation:** The mean of discounted prices should remain constant over time, 
        demonstrating the **martingale property**.
        """)
        
        fig2 = go.Figure()
        
        # Plot subset of discounted paths
        for i in range(num_display):
            fig2.add_trace(go.Scatter(
                x=time_grid,
                y=discounted_paths[i],
                mode='lines',
                line=dict(width=0.5, color='rgba(100, 149, 237, 0.2)'),
                showlegend=False,
                hoverinfo='skip'
            ))
        
        # Add mean discounted path
        fig2.add_trace(go.Scatter(
            x=time_grid,
            y=mean_discounted,
            mode='lines',
            line=dict(color='rgb(30, 144, 255)', width=3),
            name='Mean Discounted Price'
        ))
        
        # Add initial price reference line
        fig2.add_hline(
            y=S0,
            line_dash="dash",
            line_color="rgb(50, 205, 50)",
            annotation_text=f"S₀ = ${S0:.2f}",
            annotation_position="right"
        )
        
        # Add confidence band
        upper_band = mean_discounted + 1.96 * std_discounted / np.sqrt(num_simulations)
        lower_band = mean_discounted - 1.96 * std_discounted / np.sqrt(num_simulations)
        
        fig2.add_trace(go.Scatter(
            x=time_grid,
            y=upper_band,
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ))
        
        fig2.add_trace(go.Scatter(
            x=time_grid,
            y=lower_band,
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(100, 149, 237, 0.2)',
            name='95% CI',
            hoverinfo='skip'
        ))
        
        fig2.update_layout(
            title="Discounted Stock Prices (Martingale Verification)",
            xaxis_title="Time (years)",
            yaxis_title="Discounted Price ($)",
            hovermode='x unified',
            height=500,
            template='plotly_white'
        )
        
        st.plotly_chart(fig2, use_container_width=True)
        
        # Statistical Analysis
        st.subheader("Statistical Verification of Martingale Property")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Mean Discounted Price Over Time**")
            df_stats = pd.DataFrame({
                'Time': time_grid[::int(N/10)],  # Sample 10 points
                'Mean Discounted Price': mean_discounted[::int(N/10)],
                'Standard Error': std_discounted[::int(N/10)] / np.sqrt(num_simulations)
            })
            st.dataframe(df_stats.style.format({
                'Time': '{:.2f}',
                'Mean Discounted Price': '${:.4f}',
                'Standard Error': '{:.4f}'
            }), use_container_width=True)
        
        with col2:
            st.markdown("**Martingale Property Check**")
            st.metric(
                "Expected Initial Price (E[S̃₀])",
                f"${S0:.4f}",
                help="This is the theoretical starting point"
            )
            st.metric(
                "Expected Final Price (E[S̃ₜ])",
                f"${mean_discounted[-1]:.4f}",
                delta=f"{mean_discounted[-1] - S0:.4f}",
                help="Should be approximately equal to S₀"
            )
            
            # Statistical test
            std_error = std_discounted[-1] / np.sqrt(num_simulations)
            z_score = abs(mean_discounted[-1] - S0) / std_error
            
            if z_score < 1.96:
                st.success(f"✅ Martingale property verified (z-score: {z_score:.2f} < 1.96)")
            else:
                st.warning(f"⚠️ Consider more simulations (z-score: {z_score:.2f})")

# TAB 2: Option Pricing
with tab2:
    st.header("Risk-Neutral Option Pricing")
    
    if not st.session_state.simulation_run:
        st.info("👈 Please run the simulation first.")
    else:
        # Theory
        with st.expander("📖 Risk-Neutral Pricing Formula", expanded=False):
            st.markdown(r"""
            Under the **risk-neutral measure**, the price of a European call option is:
            
            $$C = e^{-rT} E^{\mathbb{Q}}[\max(S_T - K, 0)]$$
            
            Where:
            - $\mathbb{Q}$ is the risk-neutral probability measure
            - $S_T$ is the stock price at maturity
            - $K$ is the strike price
            - $r$ is the risk-free rate
            - $T$ is time to maturity
            
            The **Black-Scholes formula** provides an analytical solution:
            
            $$C = S_0 \Phi(d_1) - K e^{-rT} \Phi(d_2)$$
            
            where:
            
            $$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}, \quad d_2 = d_1 - \sigma\sqrt{T}$$
            """)
        
        bs_price = st.session_state.bs_price
        mc_price = st.session_state.mc_price
        payoffs = st.session_state.payoffs
        
        # Display results - FIXED VERSION (no hardcoded colors)
        st.subheader("Option Pricing Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### Black-Scholes Price")
            st.metric("Analytical Solution", f"${bs_price:.4f}")
        
        with col2:
            st.markdown("### Monte Carlo Price")
            st.metric("Simulated Estimate", f"${mc_price:.4f}")
        
        with col3:
            st.markdown("### Pricing Error")
            error = abs(bs_price - mc_price)
            error_pct = error / bs_price * 100
            st.metric("Relative Error", f"{error_pct:.3f}%", delta=f"${error:.4f}")
        
        st.markdown("---")
        
        # Payoff distribution
        st.subheader("Option Payoff Distribution at Maturity")
        
        fig3 = go.Figure()
        
        # Histogram of payoffs
        fig3.add_trace(go.Histogram(
            x=payoffs,
            nbinsx=50,
            name='Payoff Distribution',
            marker_color='rgb(100, 149, 237)',
            opacity=0.7
        ))
        
        # Add mean line
        fig3.add_vline(
            x=np.mean(payoffs),
            line_dash="dash",
            line_color="rgb(220, 20, 60)",
            annotation_text=f"Mean: ${np.mean(payoffs):.2f}",
            annotation_position="top right"
        )
        
        fig3.update_layout(
            title="Distribution of Option Payoffs: max(Sₜ - K, 0)",
            xaxis_title="Payoff ($)",
            yaxis_title="Frequency",
            height=400,
            template='plotly_white',
            showlegend=False
        )
        
        st.plotly_chart(fig3, use_container_width=True)
        
        # Statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Payoff Statistics**")
            payoff_stats = pd.DataFrame({
                'Metric': ['Mean Payoff', 'Std Dev', 'Min Payoff', 'Max Payoff', 'Prob(Payoff > 0)'],
                'Value': [
                    f"${np.mean(payoffs):.4f}",
                    f"${np.std(payoffs):.4f}",
                    f"${np.min(payoffs):.4f}",
                    f"${np.max(payoffs):.4f}",
                    f"{np.sum(payoffs > 0) / len(payoffs) * 100:.2f}%"
                ]
            })
            st.dataframe(payoff_stats, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("**Price Comparison**")
            comparison_df = pd.DataFrame({
                'Method': ['Black-Scholes (Analytical)', 'Monte Carlo (Simulation)'],
                'Price': [f"${bs_price:.4f}", f"${mc_price:.4f}"],
                'Standard Error': ['-', f"${np.std(payoffs) * np.exp(-r * T) / np.sqrt(num_simulations):.4f}"]
            })
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        
        # Sensitivity Analysis
        st.markdown("---")
        st.subheader("Sensitivity Analysis (Greeks)")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            # Delta approximation
            dS = 0.01 * S0
            C_up = black_scholes_call(S0 + dS, K, r, sigma, T)
            C_down = black_scholes_call(S0 - dS, K, r, sigma, T)
            delta = (C_up - C_down) / (2 * dS)
            st.metric("Delta (∂C/∂S)", f"{delta:.4f}", help="Sensitivity to stock price changes")
        
        with col2:
            # Vega approximation
            dsigma = 0.01
            C_up_vol = black_scholes_call(S0, K, r, sigma + dsigma, T)
            C_down_vol = black_scholes_call(S0, K, r, sigma - dsigma, T)
            vega = (C_up_vol - C_down_vol) / (2 * dsigma)
            st.metric("Vega (∂C/∂σ)", f"{vega:.4f}", help="Sensitivity to volatility changes")
        
        with col3:
            # Theta approximation
            dT = 1/365
            if T > dT:
                C_theta = black_scholes_call(S0, K, r, sigma, T - dT)
                theta = (C_theta - bs_price)
                st.metric("Theta (∂C/∂T)", f"{theta:.4f}", help="Time decay (daily)")
            else:
                st.metric("Theta (∂C/∂T)", "N/A", help="Time to maturity too short")
        
        with col4:
            # Gamma approximation
            gamma = (C_up - 2 * bs_price + C_down) / (dS ** 2)
            st.metric("Gamma (∂²C/∂S²)", f"{gamma:.6f}", help="Curvature of delta")

# TAB 3: Theory Summary
with tab3:
    st.header("Mathematical Framework")
    
    st.markdown(r"""
    ## Geometric Brownian Motion (GBM)
    
    Under the **risk-neutral measure** $\mathbb{Q}$, the stock price follows:
    
    $$dS_t = r S_t dt + \sigma S_t dW_t^{\mathbb{Q}}$$
    
    Where:
    - $r$ is the risk-free rate (drift under risk-neutral measure)
    - $\sigma$ is the volatility
    - $W_t^{\mathbb{Q}}$ is a Brownian motion under $\mathbb{Q}$
    
    **Solution:**
    
    $$S_T = S_0 \exp\left((r - \frac{1}{2}\sigma^2)T + \sigma W_T^{\mathbb{Q}}\right)$$
    
    ---
    
    ## The Martingale Property
    
    **Definition:** A process $X_t$ is a martingale if:
    
    $$E[X_{t+s} | \mathcal{F}_t] = X_t \quad \forall s > 0$$
    
    **Key Result:** Under the risk-neutral measure, the **discounted stock price** is a martingale:
    
    $$\tilde{S}_t = S_t e^{-rt}$$
    
    Therefore:
    
    $$E^{\mathbb{Q}}[\tilde{S}_{t+s} | \mathcal{F}_t] = \tilde{S}_t$$
    
    This implies:
    
    $$E^{\mathbb{Q}}[S_{t+s}] = S_t e^{rs}$$
    
    ---
    
    ## Risk-Neutral Valuation
    
    **Fundamental Theorem:** In an arbitrage-free market, the price of any derivative is:
    
    $$V_0 = e^{-rT} E^{\mathbb{Q}}[V_T]$$
    
    For a **European Call Option:**
    
    $$C = e^{-rT} E^{\mathbb{Q}}[\max(S_T - K, 0)]$$
    
    ---
    
    ## Black-Scholes Formula
    
    The analytical solution for a European call option:
    
    $$C = S_0 \Phi(d_1) - K e^{-rT} \Phi(d_2)$$
    
    where:
    
    $$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}$$
    
    $$d_2 = d_1 - \sigma\sqrt{T}$$
    
    and $\Phi(\cdot)$ is the standard normal cumulative distribution function.
    
    ---
    
    ## Monte Carlo Simulation
    
    **Algorithm:**
    
    1. Simulate $N$ paths of $S_T$ under the risk-neutral measure
    2. Calculate payoff for each path: $\text{Payoff}_i = \max(S_T^{(i)} - K, 0)$
    3. Estimate option price: $C \approx e^{-rT} \frac{1}{N} \sum_{i=1}^{N} \text{Payoff}_i$
    
    **Convergence:** Standard error decreases as $\mathcal{O}(1/\sqrt{N})$
    
    ---
    
    ## Why Risk-Neutral Pricing Works
    
    **Intuition:** We're not assuming investors are risk-neutral. Instead:
    
    1. We use **no-arbitrage** principles
    2. We find a probability measure $\mathbb{Q}$ where discounted prices are martingales
    3. This measure allows us to price derivatives without knowing investor preferences
    4. The market price already incorporates risk preferences through $S_0$
    
    **Key Insight:** Risk-neutral pricing is a mathematical technique, not a behavioral assumption.
    
    ---
    
    ## Greeks and Hedging
    
    The **Greeks** measure sensitivities of option prices:
    
    - **Delta** $(\Delta)$: Rate of change with respect to stock price
    - **Gamma** $(\Gamma)$: Rate of change of Delta
    - **Vega** $(\nu)$: Sensitivity to volatility
    - **Theta** $(\Theta)$: Time decay
    - **Rho** $(\rho)$: Sensitivity to interest rate
    
    These are crucial for **risk management** and **hedging strategies**.
    """)

# TAB 4: Download Data
with tab4:
    st.header("Download Simulation Data")
    
    if not st.session_state.simulation_run:
        st.info("👈 Please run the simulation first.")
    else:
        st.markdown("Download the simulation results for further analysis.")
        
        # Prepare data for download
        stock_paths = st.session_state.stock_paths
        discounted_paths = st.session_state.discounted_paths
        time_grid = st.session_state.time_grid
        
        # Sample paths for download (first 1000)
        num_download = min(1000, num_simulations)
        
        # Create DataFrame
        df_stock = pd.DataFrame(
            stock_paths[:num_download].T,
            columns=[f'Path_{i+1}' for i in range(num_download)]
        )
        df_stock.insert(0, 'Time', time_grid)
        
        df_discounted = pd.DataFrame(
            discounted_paths[:num_download].T,
            columns=[f'Path_{i+1}' for i in range(num_download)]
        )
        df_discounted.insert(0, 'Time', time_grid)
        
        # Summary statistics
        df_summary = pd.DataFrame({
            'Time': time_grid,
            'Mean_Stock_Price': np.mean(stock_paths, axis=0),
            'Std_Stock_Price': np.std(stock_paths, axis=0),
            'Mean_Discounted_Price': st.session_state.mean_discounted,
            'Std_Discounted_Price': st.session_state.std_discounted
        })
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.download_button(
                label="📥 Download Stock Paths",
                data=df_stock.to_csv(index=False).encode('utf-8'),
                file_name='stock_price_paths.csv',
                mime='text/csv',
                help=f"First {num_download} simulated stock price paths"
            )
        
        with col2:
            st.download_button(
                label="📥 Download Discounted Paths",
                data=df_discounted.to_csv(index=False).encode('utf-8'),
                file_name='discounted_price_paths.csv',
                mime='text/csv',
                help=f"First {num_download} discounted price paths"
            )
        
        with col3:
            st.download_button(
                label="📥 Download Summary Stats",
                data=df_summary.to_csv(index=False).encode('utf-8'),
                file_name='simulation_summary.csv',
                mime='text/csv',
                help="Mean and standard deviation over time"
            )
        
        # Parameter summary
        st.markdown("---")
        st.subheader("Simulation Parameters")
        
        params_df = pd.DataFrame({
            'Parameter': [
                'Initial Stock Price (S₀)',
                'Strike Price (K)',
                'Risk-Free Rate (r)',
                'Volatility (σ)',
                'Time Horizon (T)',
                'Time Steps (N)',
                'Number of Simulations',
                'Black-Scholes Price',
                'Monte Carlo Price',
                'Pricing Error (%)'
            ],
            'Value': [
                f"${S0:.2f}",
                f"${K:.2f}",
                f"{r:.4f}",
                f"{sigma:.4f}",
                f"{T:.2f} years",
                f"{N}",
                f"{num_simulations:,}",
                f"${st.session_state.bs_price:.4f}",
                f"${st.session_state.mc_price:.4f}",
                f"{abs(st.session_state.bs_price - st.session_state.mc_price) / st.session_state.bs_price * 100:.3f}%"
            ]
        })
        
        st.dataframe(params_df, use_container_width=True, hide_index=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; opacity: 0.7;'>
    <p>Built with Streamlit | Risk-Neutral Pricing Framework</p>
    <p style='font-size: 12px;'>This dashboard demonstrates martingale-based option pricing for educational purposes.</p>
</div>
""", unsafe_allow_html=True)
