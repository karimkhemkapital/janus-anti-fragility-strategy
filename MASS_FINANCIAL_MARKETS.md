---
tags: [mass, fragility, anti-fragility, taleb, beta, put-call-parity, synthetic-replication, black-scholes, volatility-smile, janus-bigravity, jpp]
type: physics-finance-bridge
---

# Mass on Financial Markets

Mathematical formalization of the physico-financial model: mass, inertia, fragility, anti-fragility.
Then: the Janus bigravity paper (Petit & D'Agostini, arXiv:0712.0067) and how it maps onto asset pairs.

---

## §1 — The Fundamental Mass Relation

Mass is resistance to acceleration.

$$F = m \cdot a$$

Applied to finance: a fragile asset has high mass — it resists change and breaks under stress.

---

## §2 — Nucleosynthesis of Stocks

A stock is modeled as a composite particle, analogous to an atomic nucleus.

$$m_{\text{atom}} \approx m_{\text{nucleons}} = m_{\text{Quarks}} + \text{Binding Energy (Gluons)}$$

The binding energy holding the stock together is the options market — calls and puts.

---

## §3 — Put-Call Parity (The "Financial Gluon" — Stoll 1969)

Conservation law. The force that holds the financial atom together.

$$C - P = S - K e^{-rT}$$

- $C$ : Call price
- $P$ : Put price
- $S$ : Spot price of the underlying
- $K$ : Strike price
- $r$ : Risk-free rate
- $T$ : Time to expiry

Any deviation from this equation is an arbitrage — the gluon breaks, the atom disintegrates.

---

## §4 — Synthetic Replication (Exact Nucleosynthesis)

A stock can be fully reconstructed from its fundamental particles:

$$\text{Stock} = \text{Bond} + \text{Call} - \text{Put}$$

At maturity $T$, the replication is exact:

$$S_T = K + \max(S_T - K,\ 0) - \max(K - S_T,\ 0)$$

The bond $K e^{-r(T-t)}$ is the "clock" — the time value that ages the matter.

---

## §5 — Market Kinetic Energy

Volatility $\sigma$ is the velocity of the asset. The kinetic energy is variance.

$$E_k = \frac{1}{2} m \sigma^2$$

$$\text{Financial Energy} \propto \sigma^2$$

This is the stress applied to the mass. A fragile asset breaks under high kinetic energy.

---

## §6 — Fragility Law

Linear relationship between variance and excess return. The mass of an asset is its sensitivity to this relationship.

$$R_{\text{excess}} = \alpha - \beta \cdot \sigma^2$$

- $\beta > 0$ : **FRAGILE** — excess return is penalized when volatility rises
- $\beta < 0$ : **ANTI-FRAGILE** — excess return increases when volatility rises
- $\beta = 0$ : **NEUTRAL** — insensitive to variance

For the MSCI World: $\beta \approx 1.8\%$ (positive mass, fragile).

---

## §7 — Excess Return

Performance net of the risk-free rate — the true return of the asset.

$$R_{\text{excess}}(t) = \ln\left(\frac{P_t}{P_{t-252}}\right) - r_f$$

Where $r_f$ is the 3-month T-Bill rate.

---

## §8 — Anti-Fragility (Negative Mass)

Certain assets gain energy from chaos. They have negative mass.

$$R_{\text{excess}} = \gamma \cdot \sigma^2, \quad \gamma > 0$$

$$\beta_{\text{Gold}} < 0, \quad \beta_{\text{BTC}} < 0$$

When the market breaks, these assets accelerate upward — the negative mass repels the shock.

---

## §9 — Financial Inertia

The resistance of an asset to a regime change.

$$I = \frac{\sigma^2}{\beta}$$

Large $\beta$ (heavy mass) → large inertia → needs a lot of energy to move the price.
Small $\beta$ → light mass → price moves easily under volatility stress.

---

## §10 — The Black-Scholes Flaw (Second-Order Asymmetry)

Black-Scholes assumes symmetric, constant volatility. Reality is asymmetric — fragile and anti-fragile assets respond differently to the same shock.

The mass-corrected GBM:

$$\frac{dS}{S} = \mu\, dt + \sigma\, dW_t - \underbrace{\beta \sigma^2\, dt}_{\text{mass term}}$$

The term $-\beta \sigma^2\, dt$ is missing from standard Black-Scholes. This is why the model systematically misprices options on fragile assets and produces the volatility smile.

Mass-corrected Black-Scholes: replace the risk-neutral drift with:

$$r_{\text{adj}} = r - \beta \sigma^2$$

---

## §11 — Complete Model Synthesis

$$\boxed{
\begin{cases}
\text{Structure:}        & S = B + C - P \\
\text{Conservation:}     & C - P = S - K e^{-rT} \\
\text{Dynamics:}         & R_{\text{excess}} = \alpha - \beta \sigma^2 \\
\text{Classification:}   & \beta > 0 \Rightarrow \text{Fragile} \quad / \quad \beta < 0 \Rightarrow \text{Anti-Fragile} \\
\text{Inertia:}          & I = \sigma^2 / \beta \\
\text{Corrected GBM:}    & dS/S = (\mu - \beta\sigma^2)\,dt + \sigma\,dW \\
\text{Corrected BS:}     & r_{\text{adj}} = r - \beta\sigma^2
\end{cases}
}$$

---

---

# Janus Bigravity — Petit & D'Agostini (arXiv:0712.0067, 2007)

This is a separate cosmological model. It does not directly follow from §1–11.
It is the physical framework that was applied to financial asset pairs as a trading signal.

---

## What the paper says

The standard cosmological model cannot explain why the expansion of the universe is accelerating without invoking "dark energy" — an entirely unobserved, unmeasured entity invented to balance the equations. Petit & D'Agostini propose a different structure: the universe is **bimetric**. Two universes coexist, each governed by its own metric:

$$g^+_{\mu\nu} \quad \text{(positive-mass universe)} \qquad g^-_{\mu\nu} \quad \text{(negative-mass universe)}$$

The negative-mass universe is invisible to optical instruments — its particles emit negative-energy photons. But it gravitationally **repels** positive-mass matter. This repulsion between the two universes drives the cosmic acceleration we observe. No dark energy. No phantom constant.

---

## The Coupled Friedmann Equations

Each universe has its own scale factor $a_+(t)$ and $a_-(t)$, normalized to 1 at the origin. Their evolution is governed by two coupled Friedmann equations:

**Positive universe (eq. 43):**

$$H_+^2 = \left(\frac{\dot{a}_+}{a_+}\right)^2 = \frac{8\pi G}{3}\left(\rho_+ - \rho_-\right)$$

**Negative universe (eq. 46):**

$$H_-^2 = \left(\frac{\dot{a}_-}{a_-}\right)^2 = \frac{8\pi G}{3}\left(\rho_- - \rho_+\right) = -H_+^2$$

The two Hubble parameters are anti-symmetric. When one universe collapses, the other expands.

---

## Matter Densities

For pressureless dust ($w = 0$), matter density scales as $a^{-3}$:

$$\rho_+(t) \propto a_+(t)^{-3}, \qquad \rho_-(t) \propto a_-(t)^{-3}$$

The equation of state: $p = w \cdot \rho$ with $w = 0$.

---

## The Critical Condition

The sign of $H_+^2$ determines the stability of the positive universe:

$$H_+^2 = \rho_+ - \rho_- \begin{cases} > 0 & \text{positive universe stable — normal expansion} \\ = 0 & \text{balance point} \\ < 0 & \textbf{positive universe collapses — metric becomes imaginary} \end{cases}$$

When $\rho_-$ overtakes $\rho_+$, the positive-universe metric loses its real structure. This is the collapse condition. In the cosmological model, this produces the accelerated expansion phase.

---

## Gravitational Potential (Eq. 48-49)

The inter-universe gravitational potential $\psi$ satisfies the Poisson equation:

$$\nabla^2 \psi_+ = 4\pi G \left(\rho_+ - \rho_-\right)$$

Anti-symmetric bimetric coupling:

$$\psi_- = -\psi_+$$

---

## How This Maps to Financial Asset Pairs

The Janus model was applied to pairs of financial assets by the following analogy:

| Cosmology | Finance |
|-----------|---------|
| Positive-mass universe, scale factor $a_+(t)$ | Risky asset price $P_+(t)$ (SPY, QQQ) |
| Negative-mass universe, scale factor $a_-(t)$ | Safe-haven price $P_-(t)$ (GLD) |
| $\rho_+ - \rho_- > 0$: stable expansion | Bull market — stay in risky asset |
| $H_+^2 < 0$: metric collapse | Crash signal — rotate to safe haven |
| Repulsion between universes | Capital flight from risk to refuge |

The financial scale factors are normalized prices:

$$R_+(t) = \frac{P_+(t)}{P_+(t_0)}, \qquad R_-(t) = \frac{P_-(t)}{P_-(t_0)}$$

The densities and Friedmann condition are then computed on the price data, strictly backward-looking. When $H_+^2 < 0$ is confirmed, the model exits the risky asset and holds the safe haven until the Raychaudhuri acceleration term $\ddot{R}_+/R_+ > 0$ signals the end of the repulsive phase.

---

*References:*
*— Petit, J.-P. & D'Agostini, G. (2007). "Bigravity as an interpretation of the cosmic acceleration." arXiv:0712.0067*
*— Stoll, H. (1969). "The Relationship Between Put and Call Option Prices." Journal of Finance.*
*— Black, F. & Scholes, M. (1973). "The Pricing of Options and Corporate Liabilities." Journal of Political Economy.*
*— Taleb, N.N. (2012). Antifragile. Random House.*

*Author: Karim Khemiri*
