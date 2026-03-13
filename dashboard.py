import threading
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import yfinance as yf
from arch import arch_model
from scipy.stats import multivariate_normal
from scipy.special import gammaln
from scipy.stats import norm, t as student_t
from numpy.linalg import slogdet, inv, cholesky

warnings.filterwarnings("ignore")

MODEL_ORDERS = [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (1, 3), (3, 2), (2, 3), (3, 3)]


def normalize_nse_ticker(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if not symbol:
        return symbol
    if symbol in {"NIFTY", "NIFTY50", "NIFTY 50", "^NSEI"}:
        return "^NSEI"
    if symbol.endswith(".NS"):
        return symbol
    return f"{symbol}.NS"


def display_ticker_name(yf_symbol: str) -> str:
    if yf_symbol == "^NSEI":
        return "NIFTY"
    return yf_symbol.replace(".NS", "")


def parse_tickers_and_weights(tickers_text: str, weights_text: str):
    raw_tickers = [t.strip() for t in tickers_text.split(",") if t.strip()]
    raw_weights = [w.strip() for w in weights_text.split(",") if w.strip()]
    if not raw_tickers:
        raise ValueError("Please enter at least one ticker.")
    if len(raw_tickers) != len(raw_weights):
        raise ValueError("Number of tickers and weights must match.")

    yf_symbols = [normalize_nse_ticker(t) for t in raw_tickers]
    display_symbols = [display_ticker_name(s) for s in yf_symbols]

    try:
        weights = np.array([float(w) for w in raw_weights], dtype=float)
    except ValueError as exc:
        raise ValueError("Weights must be numeric values separated by commas.") from exc

    if np.any(weights < 0):
        raise ValueError("Weights cannot be negative.")
    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError("Weight vector not valid: weights must sum to 1.")
    return yf_symbols, display_symbols, weights


def fetch_close_matrix(yf_symbols, display_symbols, start_date: str, end_date: str) -> pd.DataFrame:
    close_map = {}
    for yf_symbol, disp in zip(yf_symbols, display_symbols):
        data = yf.Ticker(yf_symbol).history(start=start_date, end=end_date)
        if data.empty or "Close" not in data.columns:
            raise ValueError(f"No price data found for {disp} in selected date range.")
        close = data["Close"].dropna()
        if len(close) < 30:
            raise ValueError(f"Not enough data points for {disp}. Choose a wider range.")
        close_map[disp] = close

    main_df = pd.DataFrame(close_map).dropna(how="any")
    if main_df.shape[0] < 30:
        raise ValueError("Not enough overlapping observations across selected tickers.")
    return main_df


def compute_log_returns_df(close_df: pd.DataFrame) -> pd.DataFrame:
    returns_df = np.log(close_df / close_df.shift(1)).dropna()
    if returns_df.shape[0] < 20:
        raise ValueError("Not enough valid returns after preprocessing.")
    return returns_df


def compute_portfolio_returns(returns_df: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    return pd.Series(returns_df.values @ weights, index=returns_df.index, name="PortfolioReturn")


def fetch_close_prices(symbol: str, start_date: str, end_date: str) -> pd.Series:
    yf_symbol = normalize_nse_ticker(symbol)
    disp_symbol = display_ticker_name(yf_symbol)
    df = fetch_close_matrix([yf_symbol], [disp_symbol], start_date, end_date)
    return df.iloc[:, 0]


def compute_log_returns(close: pd.Series) -> pd.Series:
    returns = np.log(close / close.shift(1)).dropna()
    if len(returns) < 20:
        raise ValueError("Not enough valid returns to compute VaR.")
    return returns


def historical_var_portfolio(portfolio_returns: pd.Series, confidence_level: float = 0.99) -> float:
    alpha = 1 - confidence_level
    return float(portfolio_returns.quantile(alpha))


def multivariate_t_loglikelihood(data: np.ndarray, mu: np.ndarray, sigma: np.ndarray, nu: float) -> float:
    T, k = data.shape
    sign, logdet = slogdet(sigma)
    if sign <= 0:
        return -np.inf
    sigma_inv = inv(sigma)
    ll = 0.0
    for i in range(T):
        x = data[i] - mu
        quad = x @ sigma_inv @ x
        term = (
            gammaln((nu + k) / 2)
            - gammaln(nu / 2)
            - 0.5 * logdet
            - (k / 2) * np.log(nu * np.pi)
            - ((nu + k) / 2) * np.log(1 + quad / nu)
        )
        ll += term
    return float(ll)


def parametric_var_portfolio(returns_df: pd.DataFrame, weights: np.ndarray, confidence_level: float = 0.99) -> dict:
    R = returns_df.values
    mu_hat = R.mean(axis=0)
    sigma_hat = np.cov(R, rowvar=False)
    sigma_hat = np.atleast_2d(sigma_hat)
    sigma_hat = sigma_hat + 1e-10 * np.eye(sigma_hat.shape[0])

    ll_normal = float(np.sum(multivariate_normal.logpdf(R, mean=mu_hat, cov=sigma_hat)))

    best_nu = None
    best_ll_t = -np.inf
    for nu in range(2, 51):
        ll = multivariate_t_loglikelihood(R, mu_hat, sigma_hat, nu)
        if ll > best_ll_t:
            best_ll_t = ll
            best_nu = nu

    chosen_model = "normal" if ll_normal > best_ll_t else "t"
    portfolio_mean = float(weights @ mu_hat)
    portfolio_var = float(weights @ sigma_hat @ weights)
    portfolio_std = float(np.sqrt(max(portfolio_var, 0.0)))

    alpha = 1 - confidence_level
    if chosen_model == "normal":
        var_return = float(norm.ppf(alpha, portfolio_mean, portfolio_std))
    else:
        var_return = float(portfolio_mean + portfolio_std * student_t.ppf(alpha, best_nu))

    return {
        "VaR_return": var_return,
        "mu_hat": mu_hat,
        "sigma_hat": sigma_hat,
        "portfolio_mean": portfolio_mean,
        "portfolio_std": portfolio_std,
        "ll_normal": ll_normal,
        "ll_t": best_ll_t,
        "best_nu": best_nu,
        "chosen_model": chosen_model,
    }


def _stable_cholesky(corr: np.ndarray) -> np.ndarray:
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = (corr + corr.T) / 2.0
    for eps in (1e-10, 1e-8, 1e-6, 1e-4):
        try:
            return cholesky(corr + eps * np.eye(corr.shape[0]))
        except Exception:
            continue
    raise ValueError("Correlation matrix is not positive definite for Monte Carlo simulation.")


def monte_carlo_var_portfolio(mu: np.ndarray, sigma: np.ndarray, weights: np.ndarray, nu: int, confidence_level: float = 0.99, n_simulations: int = 200000) -> float:
    std_dev = np.sqrt(np.diag(sigma))
    corr = sigma / np.outer(std_dev, std_dev)
    L = _stable_cholesky(corr)
    Z = student_t.rvs(df=nu, size=(n_simulations, len(weights)))
    Z_corr = Z @ L.T
    simulated_returns = mu + Z_corr * std_dev
    portfolio_sim_returns = simulated_returns @ weights
    alpha = 1 - confidence_level
    return float(np.quantile(portfolio_sim_returns, alpha))


def garch_var_models_portfolio(returns_df: pd.DataFrame, weights: np.ndarray, confidence_level: float = 0.99) -> dict:
    alpha = 1 - confidence_level
    vol_forecasts_norm = []
    vol_forecasts_t = []
    nu_estimates = []
    best_models_norm = {}
    best_models_t = {}

    for col in returns_df.columns:
        r = returns_df[col] * 100
        best_ll_norm = -np.inf
        best_res_norm = None
        best_order_norm = None
        best_ll_t = -np.inf
        best_res_t = None
        best_order_t = None

        for p, q in MODEL_ORDERS:
            try:
                model = arch_model(r, vol="GARCH", p=p, q=q, dist="normal")
                res = model.fit(disp="off")
                if res.loglikelihood > best_ll_norm:
                    best_ll_norm = res.loglikelihood
                    best_res_norm = res
                    best_order_norm = (p, q)
            except Exception:
                pass

        for p, q in MODEL_ORDERS:
            try:
                model = arch_model(r, vol="GARCH", p=p, q=q, dist="t")
                res = model.fit(disp="off")
                nu = res.params.get("nu", None)
                if nu is not None and 2 <= nu <= 50 and res.loglikelihood > best_ll_t:
                    best_ll_t = res.loglikelihood
                    best_res_t = res
                    best_order_t = (p, q)
            except Exception:
                pass

        if best_res_norm is None or best_res_t is None:
            raise ValueError(f"GARCH fitting failed for {col}. Try a longer date range.")

        best_models_norm[col] = best_order_norm
        best_models_t[col] = best_order_t
        vol_forecasts_norm.append(np.sqrt(best_res_norm.forecast(horizon=1).variance.values[-1, 0]) / 100)
        vol_forecasts_t.append(np.sqrt(best_res_t.forecast(horizon=1).variance.values[-1, 0]) / 100)
        nu_estimates.append(best_res_t.params["nu"])

    vol_forecasts_norm = np.array(vol_forecasts_norm, dtype=float)
    vol_forecasts_t = np.array(vol_forecasts_t, dtype=float)
    nu_estimates = np.array(nu_estimates, dtype=float)

    sigma_hist = returns_df.cov().values
    std_hist = np.sqrt(np.diag(sigma_hist))
    corr = sigma_hist / np.outer(std_hist, std_hist)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

    sigma_norm = np.diag(vol_forecasts_norm) @ corr @ np.diag(vol_forecasts_norm)
    sigma_t = np.diag(vol_forecasts_t) @ corr @ np.diag(vol_forecasts_t)

    portfolio_mean = float(returns_df.mean().values @ weights)
    portfolio_std_norm = float(np.sqrt(max(weights @ sigma_norm @ weights, 0.0)))
    portfolio_std_t = float(np.sqrt(max(weights @ sigma_t @ weights, 0.0)))

    garch_var_norm = float(portfolio_mean + norm.ppf(alpha) * portfolio_std_norm)
    nu_portfolio = float(np.mean(nu_estimates))
    garch_var_t = float(portfolio_mean + student_t.ppf(alpha, nu_portfolio) * portfolio_std_t)

    return {
        "VaR_norm": garch_var_norm,
        "VaR_t": garch_var_t,
        "best_models_norm": best_models_norm,
        "best_models_t": best_models_t,
        "nu_portfolio": nu_portfolio,
        "portfolio_std_norm": portfolio_std_norm,
        "portfolio_std_t": portfolio_std_t,
    }


def backtest_exceedances(returns: pd.Series, predicted_var_return: float, confidence_level: float = 0.99) -> dict:
    exceed_mask = returns <= predicted_var_return
    exceed_count = int(exceed_mask.sum())
    total_obs = int(len(returns))
    exceed_rate = exceed_count / total_obs if total_obs > 0 else np.nan
    expected_rate = 1 - confidence_level
    expected_count = expected_rate * total_obs
    exceed_dates = returns.index[exceed_mask]

    return {
        "exceed_count": exceed_count,
        "total_obs": total_obs,
        "exceed_rate": exceed_rate,
        "expected_rate": expected_rate,
        "expected_count": expected_count,
        "exceed_dates": exceed_dates,
    }


class VaRDashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NSE VaR Dashboard")
        self.geometry("1600x1060")

        self.results_tree = None
        self.output_text = None
        self.fig = None
        self.canvas = None

        self.backtest_output = None
        self.backtest_fig = None
        self.backtest_canvas = None

        self.run_btn = None
        self.backtest_btn = None

        self.latest_test_returns = None
        self.latest_predicted_return = None
        self.latest_test_meta = None

        self._build_ui()

    def _build_ui(self):
        style = ttk.Style(self)
        style.configure("TLabel", font=("Arial", 9))
        style.configure("TButton", font=("Arial", 9, "bold"))
        style.configure("Header.TLabel", font=("Arial", 12, "bold"))

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        var_tab = ttk.Frame(notebook)
        backtest_tab = ttk.Frame(notebook)
        notebook.add(var_tab, text="VaR Models")
        notebook.add(backtest_tab, text="Backtesting")

        self._build_var_tab(var_tab)
        self._build_backtest_tab(backtest_tab)

    def _build_var_tab(self, parent):
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill=tk.X, padx=8, pady=6)

        ttk.Label(control_frame, text="VaR Dashboard (NSE)", style="Header.TLabel").grid(row=0, column=0, columnspan=8, sticky="w", pady=(0, 8))

        ttk.Label(control_frame, text="Tickers (comma):").grid(row=1, column=0, sticky="w")
        self.ticker_var = tk.StringVar(value="RELIANCE, INFY, NIFTY")
        ttk.Entry(control_frame, textvariable=self.ticker_var, width=16).grid(row=1, column=1, padx=4)

        ttk.Label(control_frame, text="Start Date (YYYY-MM-DD):").grid(row=1, column=2, sticky="w")
        self.start_var = tk.StringVar(value="2021-01-01")
        ttk.Entry(control_frame, textvariable=self.start_var, width=14).grid(row=1, column=3, padx=4)

        ttk.Label(control_frame, text="End Date (YYYY-MM-DD):").grid(row=1, column=4, sticky="w")
        self.end_var = tk.StringVar(value=datetime.today().strftime("%Y-%m-%d"))
        ttk.Entry(control_frame, textvariable=self.end_var, width=14).grid(row=1, column=5, padx=4)

        ttk.Label(control_frame, text="Confidence (0-1):").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.conf_var = tk.StringVar(value="0.99")
        ttk.Entry(control_frame, textvariable=self.conf_var, width=16).grid(row=2, column=1, padx=4, pady=(6, 0))

        ttk.Label(control_frame, text="Weights (comma):").grid(row=2, column=2, sticky="w", pady=(6, 0))
        self.weights_var = tk.StringVar(value="0.4, 0.3, 0.3")
        ttk.Entry(control_frame, textvariable=self.weights_var, width=14).grid(row=2, column=3, padx=4, pady=(6, 0))

        ttk.Label(control_frame, text="MC Simulations:").grid(row=2, column=4, sticky="w", pady=(6, 0))
        self.sim_var = tk.StringVar(value="200000")
        ttk.Entry(control_frame, textvariable=self.sim_var, width=14).grid(row=2, column=5, padx=4, pady=(6, 0))

        self.run_btn = ttk.Button(control_frame, text="Run VaR Models", command=self.run_var_models)
        self.run_btn.grid(row=1, column=6, rowspan=2, padx=8)

        results_row = ttk.Frame(parent)
        results_row.pack(fill=tk.X, padx=8, pady=4)

        table_frame = ttk.LabelFrame(results_row, text="VaR Results")
        table_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        columns = ("model", "var_pct")
        self.results_tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=6)
        self.results_tree.heading("model", text="Model")
        self.results_tree.heading("var_pct", text="VaR Return (%)")
        self.results_tree.column("model", width=360, anchor="w", stretch=False)
        self.results_tree.column("var_pct", width=200, anchor="w", stretch=False)
        self.results_tree.pack(fill=tk.X, padx=6, pady=6)

        output_frame = ttk.LabelFrame(results_row, text="Diagnostics")
        output_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(6, 0))

        self.output_text = scrolledtext.ScrolledText(output_frame, height=8, width=46, wrap=tk.WORD, font=("Consolas", 9))
        self.output_text.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        test_frame = ttk.LabelFrame(parent, text="Test Data Check (Exceedance Count)")
        test_frame.pack(fill=tk.X, padx=8, pady=4)

        ttk.Label(test_frame, text="Test Start (YYYY-MM-DD):").grid(row=0, column=0, sticky="w", padx=(6, 4), pady=4)
        self.test_start_var = tk.StringVar(value="2025-01-01")
        ttk.Entry(test_frame, textvariable=self.test_start_var, width=13).grid(row=0, column=1, padx=4, pady=4)

        ttk.Label(test_frame, text="Test End (YYYY-MM-DD):").grid(row=0, column=2, sticky="w", padx=(6, 4), pady=4)
        self.test_end_var = tk.StringVar(value=datetime.today().strftime("%Y-%m-%d"))
        ttk.Entry(test_frame, textvariable=self.test_end_var, width=13).grid(row=0, column=3, padx=4, pady=4)

        ttk.Label(test_frame, text="Predicted Return (%)").grid(row=0, column=4, sticky="w", padx=(6, 4), pady=4)
        self.test_pred_var = tk.StringVar(value="-2.50")
        ttk.Entry(test_frame, textvariable=self.test_pred_var, width=12).grid(row=0, column=5, padx=4, pady=4)

        self.test_btn = ttk.Button(test_frame, text="Run Test", command=self.run_inline_test)
        self.test_btn.grid(row=0, column=6, padx=(8, 6), pady=4)

        self.test_result_var = tk.StringVar(value="Exceedance result will appear here.")
        ttk.Label(test_frame, textvariable=self.test_result_var, font=("Arial", 9, "bold")).grid(
            row=1, column=0, columnspan=7, sticky="w", padx=6, pady=(0, 5)
        )

        plot_frame = ttk.LabelFrame(parent, text="Returns and VaR Visuals")
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        self.fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 8.4))
        ax1.set_title("Daily Log Returns")
        ax2.set_title("Return Distribution")
        self.fig.subplots_adjust(left=0.06, right=0.78, bottom=0.12, top=0.90, wspace=0.28)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

    def _build_backtest_tab(self, parent):
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill=tk.X, padx=8, pady=8)

        ttk.Label(control_frame, text="VaR Exceedance Backtest", style="Header.TLabel").grid(row=0, column=0, columnspan=8, sticky="w", pady=(0, 8))

        ttk.Label(control_frame, text="Ticker:").grid(row=1, column=0, sticky="w")
        self.bt_ticker_var = tk.StringVar(value="RELIANCE")
        ttk.Entry(control_frame, textvariable=self.bt_ticker_var, width=16).grid(row=1, column=1, padx=4)

        ttk.Label(control_frame, text="Start Date (YYYY-MM-DD):").grid(row=1, column=2, sticky="w")
        self.bt_start_var = tk.StringVar(value="2025-01-01")
        ttk.Entry(control_frame, textvariable=self.bt_start_var, width=14).grid(row=1, column=3, padx=4)

        ttk.Label(control_frame, text="End Date (YYYY-MM-DD):").grid(row=1, column=4, sticky="w")
        self.bt_end_var = tk.StringVar(value=datetime.today().strftime("%Y-%m-%d"))
        ttk.Entry(control_frame, textvariable=self.bt_end_var, width=14).grid(row=1, column=5, padx=4)

        ttk.Label(control_frame, text="Predicted VaR (%) e.g. -2.50:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.bt_var_var = tk.StringVar(value="-2.50")
        ttk.Entry(control_frame, textvariable=self.bt_var_var, width=16).grid(row=2, column=1, padx=4, pady=(6, 0))

        ttk.Label(control_frame, text="Confidence (0-1):").grid(row=2, column=2, sticky="w", pady=(6, 0))
        self.bt_conf_var = tk.StringVar(value="0.99")
        ttk.Entry(control_frame, textvariable=self.bt_conf_var, width=14).grid(row=2, column=3, padx=4, pady=(6, 0))

        self.backtest_btn = ttk.Button(control_frame, text="Run Backtest", command=self.run_backtest)
        self.backtest_btn.grid(row=1, column=6, rowspan=2, padx=8)

        output_frame = ttk.LabelFrame(parent, text="Backtest Output")
        output_frame.pack(fill=tk.BOTH, expand=False, padx=8, pady=6)

        self.backtest_output = scrolledtext.ScrolledText(output_frame, height=10, wrap=tk.WORD, font=("Consolas", 10))
        self.backtest_output.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        plot_frame = ttk.LabelFrame(parent, text="Backtest Plot")
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        self.backtest_fig, ax = plt.subplots(figsize=(17.5, 6.8))
        ax.set_title("Backtest Returns vs Predicted VaR")
        self.backtest_fig.subplots_adjust(left=0.08, right=0.78, bottom=0.12, top=0.90)

        self.backtest_canvas = FigureCanvasTkAgg(self.backtest_fig, master=plot_frame)
        self.backtest_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

    def _validate_date(self, date_text: str) -> str:
        try:
            parsed = pd.to_datetime(date_text)
            return parsed.strftime("%Y-%m-%d")
        except Exception as exc:
            raise ValueError(f"Invalid date format: {date_text}") from exc

    def run_var_models(self):
        self.run_btn.config(state=tk.DISABLED)
        threading.Thread(target=self._run_var_models_worker, daemon=True).start()

    def _run_var_models_worker(self):
        try:
            yf_symbols, display_symbols, weights = parse_tickers_and_weights(self.ticker_var.get(), self.weights_var.get())
            start = self._validate_date(self.start_var.get())
            end = self._validate_date(self.end_var.get())

            confidence = float(self.conf_var.get())
            if not (0.80 < confidence < 0.9999):
                raise ValueError("Confidence must be between 0.80 and 0.9999")

            n_sim = int(self.sim_var.get())
            if n_sim < 10000:
                raise ValueError("Use at least 10,000 Monte Carlo simulations")

            main_df = fetch_close_matrix(yf_symbols, display_symbols, start, end)
            returns_df = compute_log_returns_df(main_df)
            portfolio_returns = compute_portfolio_returns(returns_df, weights)

            h_var = historical_var_portfolio(portfolio_returns, confidence)

            p = parametric_var_portfolio(returns_df, weights, confidence)
            p_var = p["VaR_return"]

            nu_for_mc = int(p["best_nu"] if p["best_nu"] is not None else 10)
            mc_var = monte_carlo_var_portfolio(p["mu_hat"], p["sigma_hat"], weights, nu_for_mc, confidence, n_sim)

            g = garch_var_models_portfolio(returns_df, weights, confidence)
            g_norm = g["VaR_norm"]
            g_t = g["VaR_t"]

            rows = [
                ("Historical VaR", h_var),
                (f"Parametric VaR ({p['chosen_model']})", p_var),
                (f"Monte Carlo VaR (t, nu={nu_for_mc})", mc_var),
                ("Gaussian GARCH VaR", g_norm),
                ("Student-t GARCH VaR", g_t),
            ]

            self.after(0, lambda: self._update_var_ui(display_symbols, weights, portfolio_returns, rows, p, g))

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Error", str(e)))
        finally:
            self.after(0, lambda: self.run_btn.config(state=tk.NORMAL))

    def _update_var_ui(self, symbols, weights, portfolio_returns, rows, p, g):
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)

        for name, var_ret in rows:
            self.results_tree.insert("", tk.END, values=(name, f"{var_ret * 100:.4f}"))

        self.output_text.delete("1.0", tk.END)
        weight_text = ", ".join([f"{s}:{w:.3f}" for s, w in zip(symbols, weights)])
        diagnostics = [
            f"Portfolio: {', '.join(symbols)}",
            f"Weights: {weight_text}",
            f"Observations: {len(portfolio_returns)} trading days",
            f"Mean portfolio log return: {portfolio_returns.mean():.6f}",
            f"Std dev portfolio log return: {portfolio_returns.std(ddof=1):.6f}",
            "",
            "Parametric model selection (as in notebook):",
            f"- Normal log-likelihood: {p['ll_normal']:.2f}",
            f"- Best t log-likelihood: {p['ll_t']:.2f}",
            f"- Best nu: {p['best_nu']}",
            f"- Chosen model: {p['chosen_model']}",
            "",
            "GARCH model selection:",
            f"- Avg t dof across assets: {g['nu_portfolio']:.2f}",
            f"- Forecast portfolio sigma (normal): {g['portfolio_std_norm']:.6f}",
            f"- Forecast portfolio sigma (t): {g['portfolio_std_t']:.6f}",
        ]
        self.output_text.insert(tk.END, "\n".join(diagnostics))

        if self.latest_test_returns is not None and self.latest_predicted_return is not None:
            self._update_main_plots_with_test_data()

    def run_inline_test(self):
        self.test_btn.config(state=tk.DISABLED)
        threading.Thread(target=self._run_inline_test_worker, daemon=True).start()

    def _run_inline_test_worker(self):
        try:
            yf_symbols, display_symbols, weights = parse_tickers_and_weights(self.ticker_var.get(), self.weights_var.get())
            test_start = self._validate_date(self.test_start_var.get())
            test_end = self._validate_date(self.test_end_var.get())

            predicted_pct = float(self.test_pred_var.get())
            predicted_return = predicted_pct / 100.0
            if predicted_return > 0:
                predicted_return = -predicted_return

            test_df = fetch_close_matrix(yf_symbols, display_symbols, test_start, test_end)
            test_returns_df = compute_log_returns_df(test_df)
            portfolio_test_returns = compute_portfolio_returns(test_returns_df, weights)
            result = backtest_exceedances(portfolio_test_returns, predicted_return, float(self.conf_var.get()))
            self.latest_test_returns = portfolio_test_returns
            self.latest_predicted_return = predicted_return
            self.latest_test_meta = (", ".join(display_symbols), test_start, test_end)

            msg = (
                f"{', '.join(display_symbols)} | {test_start} to {test_end} | threshold {predicted_return * 100:.4f}% : "
                f"{result['exceed_count']} exceedances out of {result['total_obs']} observations."
            )
            self.after(0, lambda: self.test_result_var.set(msg))
            self.after(0, self._update_main_plots_with_test_data)
        except Exception as e:
            self.after(0, lambda: self.test_result_var.set(f"Test failed: {e}"))
        finally:
            self.after(0, lambda: self.test_btn.config(state=tk.NORMAL))

    def _update_main_plots_with_test_data(self):
        returns = self.latest_test_returns
        predicted_return = self.latest_predicted_return
        if returns is None or predicted_return is None:
            return

        symbol, test_start, test_end = self.latest_test_meta

        self.fig.clf()
        ax1 = self.fig.add_subplot(1, 2, 1)
        ax2 = self.fig.add_subplot(1, 2, 2)

        ax1.plot(returns.index, returns.values, color="steelblue", linewidth=1.0, label="Test log returns")
        ax1.axhline(predicted_return, linestyle="--", linewidth=1.4, color="crimson")
        ax1.set_title(f"Test Log Returns ({symbol})", fontsize=14)
        ax1.set_xlabel("Date")
        ax1.set_ylabel("Log Return")
        ax1.tick_params(axis="x", labelrotation=30)
        ax1.grid(alpha=0.25)

        ax2.hist(returns.values, bins=50, color="slategray", alpha=0.8)
        ax2.axvline(
            predicted_return,
            linestyle="--",
            linewidth=1.4,
            color="crimson",
            label=f"Predicted return ({predicted_return * 100:.4f}%)",
        )
        ax2.set_title(f"Test Return Distribution ({test_start} to {test_end})", fontsize=14)
        ax2.set_xlabel("Log Return")
        ax2.set_ylabel("Frequency")
        ax2.grid(alpha=0.25)

        handles, labels = ax2.get_legend_handles_labels()
        self.fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.80, 0.5), fontsize=10, frameon=True)
        self.fig.subplots_adjust(left=0.06, right=0.78, bottom=0.12, top=0.90, wspace=0.28)
        self.canvas.draw_idle()

    def run_backtest(self):
        self.backtest_btn.config(state=tk.DISABLED)
        threading.Thread(target=self._run_backtest_worker, daemon=True).start()

    def _run_backtest_worker(self):
        try:
            symbol = normalize_nse_ticker(self.bt_ticker_var.get())
            start = self._validate_date(self.bt_start_var.get())
            end = self._validate_date(self.bt_end_var.get())

            confidence = float(self.bt_conf_var.get())
            if not (0.80 < confidence < 0.9999):
                raise ValueError("Confidence must be between 0.80 and 0.9999")

            predicted_var_pct = float(self.bt_var_var.get())
            predicted_var_return = predicted_var_pct / 100.0
            if predicted_var_return > 0:
                predicted_var_return = -predicted_var_return

            close = fetch_close_prices(symbol, start, end)
            returns = compute_log_returns(close)

            bt = backtest_exceedances(returns, predicted_var_return, confidence)
            self.after(0, lambda: self._update_backtest_ui(symbol, returns, predicted_var_return, bt, confidence))

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Backtest Error", str(e)))
        finally:
            self.after(0, lambda: self.backtest_btn.config(state=tk.NORMAL))

    def _update_backtest_ui(self, symbol, returns, predicted_var_return, bt, confidence):
        self.backtest_output.delete("1.0", tk.END)

        lines = [
            f"Ticker: {symbol}",
            f"Observations: {bt['total_obs']}",
            f"Predicted VaR threshold: {predicted_var_return * 100:.4f}%",
            f"Exceedances: {bt['exceed_count']} out of {bt['total_obs']}",
            f"Observed exceedance rate: {bt['exceed_rate'] * 100:.2f}%",
            f"Expected exceedance rate (@ confidence {confidence:.2%}): {bt['expected_rate'] * 100:.2f}%",
            f"Expected exceedance count: {bt['expected_count']:.2f}",
        ]

        if bt["exceed_count"] > 0:
            sample_dates = [d.strftime("%Y-%m-%d") for d in bt["exceed_dates"][:10]]
            lines.append("")
            lines.append("First exceedance dates (up to 10):")
            lines.extend(sample_dates)

        self.backtest_output.insert(tk.END, "\n".join(lines))

        self.backtest_fig.clf()
        ax = self.backtest_fig.add_subplot(1, 1, 1)
        ax.plot(returns.index, returns.values, color="midnightblue", linewidth=1.0, label="Daily log returns")
        ax.axhline(predicted_var_return, color="crimson", linestyle="--", linewidth=1.3, label="Predicted VaR threshold")

        exceed_returns = returns[returns <= predicted_var_return]
        if len(exceed_returns) > 0:
            ax.scatter(exceed_returns.index, exceed_returns.values, color="red", s=20, label="Exceedances")

        ax.set_title("Backtest: Returns vs Predicted VaR")
        ax.set_xlabel("Date")
        ax.set_ylabel("Log Return")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
        ax.grid(alpha=0.25)

        self.backtest_fig.subplots_adjust(left=0.08, right=0.78, bottom=0.12, top=0.90)
        self.backtest_canvas.draw_idle()


def main():
    app = VaRDashboard()
    app.mainloop()


if __name__ == "__main__":
    main()
