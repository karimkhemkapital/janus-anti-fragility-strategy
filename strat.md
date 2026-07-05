In 2007, physicist Jean-Pierre Petit and his co-author G. D'Agostini published a paper titled *"Bigravity as an interpretation of the cosmic acceleration"* (arXiv:0712.0067). 

Their starting question is simple and vertiginous: why is the expansion of the universe accelerating? 

The official answer from physics is dark energy. And here is the reality: nobody has ever observed it, nobody has ever measured it, nobody has ever produced a single direct proof of its existence. It is a mathematical patch invented to make the equations work a ghost that the scientific community has been trying to validate at any cost for decades, sinking billions into experiments that consistently come back empty. 

Petit and D'Agostini refuse this intellectual dead end and propose a more serious alternative...

What if there existed a twin universe, populated by negative-mass matter, invisible to our instruments because its particles emit negative-energy photons but which interacts with ours in a repulsive way? 

It would be this repulsion between the two universes that produces the cosmic acceleration we observe. 

No phantom force. No unverifiable constant. A physical structure. 

This model is called Janus bigravity.

What is striking is that this mathematical structure... two coupled systems, one of positive mass, the other of negative mass, in permanent tension describes with troubling precision something we observe every day in financial markets.

When an investor is afraid, they do not destroy their capital they move it. 

They flee the risky asset toward the safe haven. SPY on one side, GLD on the other. 

A positive universe, carrying growth. A negative universe, carrying pressure and defense. 

Both coexist, coupled, in permanent tension exactly as in Petit's model.

I decided to exploit this trading path. 

The idea is to model each pair of assets (SPY/GLD, QQQ/GLD, AAPL/GLD) as two interacting universes. 

We compute their respective expansion factors... the a+ and a- of the paper - from historical prices, with causal derivatives used for the return-to-growth exit. 

But the strategy paper does not use the raw cosmological dust rule rho = 1/R^3 as the trading density. The primitive object is the signed variance-response law: R_excess,t = alpha - beta*sigma2_t + epsilon_t. A positive beta means fragile variance drag. A negative beta is the negative financial-mass state: a reversed response to variance.

The financial density is therefore constrained by dynamic beta and causal variance stress: M_plus(t)=max(beta_plus(t),0), M_minus(t)=max(-beta_minus(t),0), S_i(t)=max(v_i(t)/b_i(t)-1,0), rho_plus(t)=M_plus(t)/(1+S_plus(t)), and rho_minus(t)=M_minus(t)*S_plus(t)/(1+S_minus(t)). We monitor H_plus2 = rho_plus - rho_minus.

As long as it is positive, the positive universe dominates: the market is healthy. 

When it goes negative when the pressure of the refuge twin exceeds that of the risky asset the structure tips over. 

That is the crash signal.

What validates the hypothesis is that this tipping is not arbitrary. 

Fast crashes like COVID in March 2020 produce violent and instantaneous shifts in H_plus2. 

Slow bear markets like 2022 produce a diffuse and prolonged pressure, where rho_minus gradually erodes rho_plus over several months. 

The model captures both, because it measures the signed response to variance, transforms it into constrained growth and pressure density fields, and only then reduces the state to a density crossing.

On the current code archive, the tested interval is 2015-01-02 through 2026-04-17. The code uses 2026-04-18 as the yfinance end date because that endpoint is exclusive.

The canonical experiments are SPY/GLD and QQQ/GLD: beta_plus > 0 on the growth leg and beta_minus < 0 on the pressure leg. AAPL/GLD is not the canonical proof; it is the state-change experiment showing that a ticker can change response nature across regimes.

The current XLSX reports the executed gross strategy at Sharpe 1.097 for SPY/GLD, 1.066 for QQQ/GLD, and 1.071 for AAPL/GLD. The signal is not validated by static exposure to GLD: same-exposure, randomized timing, cost, event, bootstrap, and parameter-grid controls must separate passive refuge allocation from density-timed switching.

A Sharpe above 1 is not trivial. 

It does not come from parameter optimization or look-ahead bias. The regime variable G_t is adapted to the information available at the close of day t, and the executable allocation is lagged: w_minus(t)=G_{t-1}, w_plus(t)=1-G_{t-1}.

It comes from the fact that the signal detects a real operational structure in the data: signed response + constrained density + causal lag = executable antifragile strategy.

This theoretical foundation is what distinguishes this approach from a classical empirical technical indicator.

The backtest supports the hypothesis on the disclosed archive, but the claim remains falsifiable from workbook columns: beta signs, density reconstruction, H_plus2 balance, regime recursion, lagged positions, strategy returns, and exposure-preserving controls must all reconstruct.

But it raises as many questions as it answers. Why do some pairs respond better than others? 

How does the signal behave on non-American markets, on crypto, on bonds? What is its robustness across different macroeconomic regimes? How does the option layer extend beyond the current snapshot-only conservation audit into a historical parity audit without mixing it with the spot-driven density switch? 

These are the questions that define the next phase of work. This framework is a solid and promising starting point it will take between 6 and 8 months of serious R&D to turn it into a complete, robust algorithm ready for live deployment.


*Jean-Pierre Petit & G. D'Agostini, "Bigravity as an interpretation of the cosmic acceleration", arXiv:0712.0067 (2007)*

*Author: Karim Khemiri econophysicist*
