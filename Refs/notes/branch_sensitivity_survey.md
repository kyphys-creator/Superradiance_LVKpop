# Literature survey: is the branch alternation (E100–E102) already known?

Compiled 2026-12-27. Question: has anyone reported that the multi-level kinetic evolution of a
self-interacting cloud flips between two branches under a ~1% change of the decay constant (or of α),
moving the spin-down time by more than a decade (research note E100–E102)? If so, how is it described
and how does it enter the conclusions?

**Answer: no paper read here reports it.** The closest statements are in 2611.15865 (non-converged
regions, fragile oscillations), 2404.16265 (competition between modes, "branching") and 2211.01949
(dependence on the seed of the secondary mode). All of them conclude, or assume, that the black-hole
spin evolution is robust.

## Method

- INSPIRE, citing records of 2011.11646 (recid 1832641) and 2412.03655 (recid 2856292), queried with
  `refersto:recid:<n>`: 363 distinct records (2026-12-27).
- Title/abstract keyword filter (sensitivity, seed, initial condition, instability, multiple modes,
  kinetic, coupled, ...): 156 records. From these, the papers that evolve several self-interacting levels
  in time were selected by reading titles and abstracts.
- Full text read from the arXiv HTML pages (not downloaded into `Refs/arxiv/`). 2412.03655, 2011.11646
  and 2607.01317 were searched in the local copies.

Legend:
- **[confirmed]** = the quoted words were found in the arXiv HTML text (or local copy) on 2026-12-27.
- **[unconfirmed]** = reported by a reading helper from a summary of the page; not checked against the text.
- **[mine]** = interpretation of this note, not a statement of the paper.

Not covered: the other ~350 citing records, numerical-relativity simulations, and the same mathematics in
other fields (mode competition in lasers, multi-level atomic rate equations). Section, figure and equation
numbers below are those of the arXiv HTML version read; they were not cross-checked against the PDFs.

## 1. 2611.15865 — Cannizzaro, Spieksma, Witte, "Toward the minimal set of states in axion superradiance" (v1)

Model: nearly 300 coupled states, truncation raised up to n_max = 45; M = 10, 10^4, 10^8 M_sun.

- Abstract: in small regions of parameter space "we are unable to identify converged solutions"; wide
  resonant features and nearly degenerate scattering rates move mass to states with n ≳ 45. **[confirmed]**
- Two notions of convergence. Black-hole convergence: allows "the spin-down to move by up to 30 % in time"
  with spin and mass agreeing to 1%; the time shift "roughly corresponds to rescaling f_a by a factor of
  1.14"; reached over the whole grid at n_max = 8. Cloud convergence: often needs n ~ 40, and fails at the
  red points of their Fig. 3. **[confirmed]**
- Oscillations of the occupation numbers (their Fig. 11): said to be physical, from "an instability in how
  energy and angular momentum circulate among the quasi-bound states"; also seen in the first calculations
  of their Ref. [77]. "Their presence is, however, fragile. Small changes to the system can remove them".
  Example: f_a = 10^12 GeV, α = 0.2, period ≈ 200 yr at n_max = 15 and 18, gone when the |n66> tower is
  extended to n = 45. Resolving them slows the integration by ~10^2. **[confirmed]**
- One final state (α = 1.0, f_a = 10^14 GeV) is called "a delicate equilibrium". **[confirmed]**
- Seed: ε_nlm(0) = 1/(G M^2), i.e. one quantum per state; the growth delay "depends logarithmically on the
  seed". No test with other seeds; quantum fluctuations as a source of a stochastic outcome are not
  mentioned (the phrase does not occur in the text). **[confirmed]**
- Numerics: tolerances and time steps are adjusted "according to the shortest relevant dynamical
  timescale". No test of tolerance dependence found. **[confirmed for the quote; absence = mine]**
- Conclusions: "the spin-down is far more robust than the occupation numbers"; "our results confirm
  existing bounds rather than weaken them"; the difficult dynamics "poses a challenge for future parameter
  inference". **[confirmed]**
- Which (α, f_a) cells are red in their Fig. 3 could not be read from the text. **[unconfirmed]**

**[mine]** Their convergence test varies the truncation n_max on a coarse (α, f_a) grid. It does not vary
f_a or α finely at fixed truncation, which is where E100–E102 see the alternation. A jump of 1.2–1.4 dex
in time would fail their 30% criterion if it appeared between two truncations.

## 2. 2404.16265 — Omiya, Takahashi, Tanaka, Yoshino, deci-Hz GW from self-interacting clouds (v1)

Model: relativistic, modes up to l = m = 4.

- Abstract: mode coupling results "in complicated branching of evolution". **[confirmed]**
- Where the l = m = 3 and l = m = 4 windows overlap, "the one with the larger effective growth rate will
  be excited, and the other mode is depleted". **[confirmed]**
- For initial spin 0.99: "We observe the transition around F_a ~ 10^-3 and F_a ~ 10^-4", set by "the
  competition between the decay of the l = m = 1 cloud and the excitation of the l = m = 4 cloud".
  The duration "is determined in a complicated way". **[confirmed]**
- Seed: initial cloud mass 10^-10 of the black-hole mass, "just set to a sufficiently small value";
  dependence on it is deferred to their earlier paper. **[confirmed]**
- Spin-down by higher multipoles "starts to function much earlier" than without interactions for
  F_a ≲ 10^-1. **[confirmed]**

**[mine]** This is winner-takes-all competition between modes with transitions in F_a, the same kind of
mechanism as in E95/E100, but described as smooth regime changes on a coarse scan, not as alternation
under percent-level changes. Consequences for spin-based limits are not quantified.

## 3. 2211.01949 — Omiya, Takahashi, Tanaka, Yoshino, impact of multiple modes (v1)

- The maximum energy of the primary cloud depends on the initial energy of the secondary cloud: "As
  E_2(t_ini) is reduced, the maximum energy of E_1 increases". **[confirmed]**
- Abstract: dissipation saturates the instability "even if the secondary cloud starts with quantum
  fluctuations"; the condensate settles to a quasi-stationary two-mode state. **[confirmed]**
- When the l = m = 2 mode grows first and μM < 0.8, "a quasi-stationary state is not achieved"; the
  nonlinear calculation was not done ("leaving it for future work"). **[confirmed]**
- Size of the seed dependence (roughly logarithmic, their Eq. 86, Figs. 8–9). **[unconfirmed]**

## 4. 2611.18833 — Foster, Rodd, gravitational Auger effect (v1)

Model: 33 levels, gravitational self-interaction, hydrogenic rates.

- Overtones "take turns reaching quasi-equilibrium with 322", giving a slower spin-down to the 322
  threshold; the 322-driven spin-down "varies considerably between the two-level and full models".
  **[confirmed]**
- Abstract: "Black hole spin-down remains more robust", but for higher modes it starts earlier and is
  slower. Main text: the two effects push spin-based constraints in opposite directions, "so their net
  impact is unclear", and a population-level analysis is needed. **[confirmed]**
- Results for 211, 322 and the spin-down are stated to be "robust to the inclusion of further levels"
  (convergence tests in their Supplemental Material). **[confirmed]** Details of those tests and the
  seed (one quantum). **[unconfirmed]**

## 5. 2412.03655 — Witte, Mummery (local copy)

- States that precision predictions of spin down are not yet available, because many levels are needed.
  Stability is tested by comparing n ≤ 3, 4, 5 on a grid of α and f_a (final-spin figure). **[confirmed]**
- No statement on sensitivity to small changes of f_a or α, to the seed, or on a stochastic outcome
  (searched the LaTeX source for sensitiv-, seed, initial condition, discontinu-, stochast-). **[confirmed
  absence in the search; = mine]**

## 6. Papers that use the multi-level evolution for constraints

- 2507.21788 (Caputo, Franciolini, Witte, GW231123): fiducial analysis "with all states n ≤ 5", rates from
  the procedure of 2412.03655; "small differences in the resulting limits" between posterior-sample sets;
  the multi-bump shape of the limit is attributed to the two black holes. Nothing on sensitivity of the
  evolution itself. **[confirmed]**
- 2607.01317 (Ning, Safdi, Welch, GWTC-5; local copy): self-interactions at the QCD-axion decay constant
  have "a generally negligible effect on the final spins"; the final spin "may be altered by up to ∼0.05
  in some cases". **[confirmed]**
- 2610.11091 (Aswathi, Sun; review): bosenova-threshold-only treatments reach f_a "up to an order of
  magnitude smaller than treatments including level mixing"; the GWTC-2 and GWTC-5 population analyses
  model spin-down "in the free-field limit, without explicitly including self-interactions".
  **[confirmed]**
- 2609.33596 (Guo, Brito, Yuan; two-mode, stochastic background): seeds N(0) = 1 for both modes, GW energy
  set to zero for α > 0.22 to stay inside the two-mode validity. **[unconfirmed]**
- 2011.11646 (Baryakhtar, Galanis, Lasenby, Simon; local copy): text search for sensitivity/seed terms
  found the usual statement that growth starts from quantum fluctuations and nothing on branch
  sensitivity. **[mine, from a keyword search only]**

## Reading

- The field's working assumption is that the cloud content is uncertain but the spin evolution is robust
  (2611.15865, 2611.18833). E100–E102 show a range (α = 0.155–0.223, log10 f = 14.75–15.75 in GeV) where,
  in our setup, the spin-down time itself is not robust.
- Two ingredients of our result do appear separately: competition between levels with regime changes in
  the decay constant (2404.16265), and fragility under small changes of the system (2611.15865, for
  oscillations and with respect to the truncation).
- No population analysis with self-interactions exists yet according to the review 2610.11091.
- Before any claim of novelty in the manuscript: read 2611.15865 Fig. 3 and its appendices in the PDF, and
  check whether our range overlaps their non-converged points; our runs use a different level set
  (n ≤ 8 plus part of n = 9) and Kerr gravitational-wave rates.

---

# Part 2 (2026-12-27): field simulations, laser physics, atomic superradiance, nonlinear dynamics

Same question, wider net. Three literature searches were run by reading helpers (web search); the items
marked **[confirmed]** below were then opened and checked here (ar5iv / arXiv / OSTI pages). Items marked
**[helper]** were reported by a helper from an abstract, record page or search snippet and were not
checked here; APS and Springer pages could not be opened, so most pre-arXiv classics are in this class.

**Answer: still no precedent for the specific effect** (the winner of an exponential-growth race from a
one-quantum seed alternating several times within a few-percent smooth change of a coupling, in noise-free
equations). What exists: (i) noise-seeded races, always treated statistically; (ii) deterministic mode
switching under a parameter scan, always a steady-state effect; (iii) deterministic fractal alternation of
a binary outcome in unrelated systems.

## 7. Field-equation simulations of superradiant clouds

No simulation reaches the regime of E100–E102: runs last 10^3–10^4 M from O(1) amplitudes at one or a
few parameter points. Partial analogues:

- 1203.5070, Yoshino & Kodama (sine-Gordon field on Kerr, a/M = 0.99, Mμ = 0.4). The state of one run
  rescaled by C = 1.05, 1.08, 1.09: at C = 1.08 a large ingoing flux (bosenova) appears around
  t/M = 8000; after the burst "small explosions happen intermittently". The criterion is mainly the cloud
  energy, but "it would depend also on the detailed structure of the axion cloud". The long-term fate
  needs "a very-long-term simulation or construction of a good approximate model". **[confirmed]**
  That C = 1.05 shows no bosenova up to 10^4 M and C = 1.09 one near 4500 M. **[helper]**
- 1505.00714, Yoshino & Kodama. Run (3): l = m = 1 at amplitude 0.70 plus l = m = 2 at 0.01, Mμ = 0.40.
  The small mode "grows to become order one analogously to the resonance by a forced oscillation"; the
  evolution "is strongly affected by the mixture of additional modes ... even if they are small"; "it is
  very difficult to predict the final fate of the l = m = 2 mode". Linear analysis: for a rapidly
  rotating hole "an overtone mode may grow first in the l = m = 3 mode". Thresholds at Mμ = 0.30:
  amplitude 0.40 no bosenova, 0.45 bosenova. **[confirmed]**
- 1812.02758, Ficarra, Pani, Witek (quasi-adiabatic multi-mode evolution with spin, no self-interaction).
  The dynamics "depend strongly on the energy of the seed"; for seeds from quantum fluctuations "the
  effect of nonsuperradiant modes is negligible"; exclusion regions in the Regge plane persist.
  **[confirmed]**
- **[helper]**, not checked: 2510.07467 Siemonsen (ergoregion instability: smooth saturation for one-mode
  data, weakly turbulent cascade for two-mode data); 2109.06901 Chesler (AdS: fine structure of the end
  state depends on the seed, horizon area does not); 1601.01384 Bosch, Green, Lehner (charged AdS: many
  modes grow, a unique one survives); 1704.04791 East & Pretorius and 1807.00043 East (vector field:
  smooth saturation, insensitive to the perturbation); 1203.4681 Mocanu & Grumiller (toy model of
  repeated bosenovae, self-organized criticality).

**[mine]** These show amplitude thresholds and strong effects of a small second mode, in amplitude or in
initial data. None scans f or α finely, and none follows a race from small seeds.

## 8. Noise-seeded races: the standard treatment is statistical

- cond-mat/9707147, San Miguel & Toral, "Stochastic effects in physical systems", Sec. 3 (decay of an
  unstable state, laser switch-on). "Noise starts the decay process and fluctuations are amplified during
  the transient dynamics." The mean passage time "diverges logarithmically with ε" (noise strength) while
  its variance is "independent of ε in the limit of small noise intensity". Quasideterministic theory
  (QDT): each trajectory is a deterministic nonlinear transformation of a Gaussian random effective
  initial condition. **[confirmed]**
- cond-mat/9905425, Moore & Meystre (superradiant Rayleigh scattering from a condensate): scattering-rate
  anisotropy and condensate depletion "lead to mode competition"; the response "is highly sensitive to
  initial quantum fluctuations which cause large run to run variations". **[confirmed, abstract]**
- 1102.5199, Buchmann, Nikolopoulos, Zobay, Lambropoulos, J. Phys. B 44, 025301 (2011): passage-time
  probability distributions of those pulses from the early stage. **[confirmed, abstract]**
- 0804.3758, Zhukovsky, Chigrin, Kroha (two-mode microlaser, bistable regime): "The mode that has an
  advantage in the beginning determines the domain of attraction". **[confirmed]**
- **[helper]**, classics not opened: Haake, PRL 41, 1685 (1978), decay of unstable states; Haake, King,
  Schröder, Haus, Glauber, Phys. Rev. A 20, 2047 (1979) and 23, 1322 (1981), delay-time statistics of
  superfluorescence; Polder, Schuurmans, Vrehen, Phys. Rev. A 19, 1192 (1979) (relative delay spread
  ~ 2.3/ln N); Gross & Haroche, Phys. Rep. 93, 301 (1982); Roy, Short, Durnin, Mandel, PRL 45, 1486
  (1980) and Lett & Mandel, JOSA B 2, 1615 (1985) (first-passage statistics and noise-driven switching in
  two-mode lasers); Lamb, Phys. Rev. 134, A1429 (1964) (two-mode competition); Walmsley & Raymer, PRL 50,
  962 (1983) (macroscopic quantum fluctuations in stimulated Raman scattering); Saldin, Schneidmiller,
  Yurkov 0912.4161 (start-up from shot noise in free-electron lasers); Whaley et al., IEEE Trans. Plasma
  Sci. 22, 850 (1994) (gyrotron mode competition depends on the start-up scenario).

**[mine]** This is the literature of our seed. Its rule is that a mode grown from quantum noise reaches a
given level at a time uncertain by about one e-folding time, whatever the noise strength. Where two of our
levels reach the nonlinear stage within about one e-folding time of each other, the physical outcome would
be a probability of each branch, and the deterministic alternation of E100–E102 is the noise-free limit of
that. Not tested in our runs (seed size has not been varied).

## 9. Deterministic selection among many bosonic modes (steady state)

- 1504.07816, Knebel, Weber, Krüger, Frey (occupation numbers with pairwise transfer; antisymmetric
  Lotka–Volterra): "The condensation proceeds exponentially fast, but the system never comes to rest";
  the set of surviving states "is unique and, thus, determined by the antisymmetric matrix A".
  **[confirmed]**
- 1705.02173, Hesten, Nyman, Mintert (modes sharing one molecular reservoir): modes "can loose their
  macroscopic occupation as the pump rate is increased"; the change of the reservoir needed "is rather
  minute". **[confirmed]**
- **[helper]**: Vorberg et al. 1308.2776 (selected set changes at fine-tuned parameters); Ge et al.
  1504.08018 and Saxena et al., Nat. Commun. 13, 6493 (2022) (mode switching and strong pump sensitivity
  in steady-state lasers); optical parametric oscillator mode and cluster hops (physics/0605211,
  quant-ph/0212113): regular, fine-grained hopping under a smooth cavity-length scan, by a
  lowest-threshold rule; Behunin et al. 1802.03894 (cascaded Brillouin orders).

**[mine]** Same class of equations as ours, but the selection is a property of the steady state, not of a
transient race, and it gives a few transitions in a phase diagram, not dense alternation.

## 10. Deterministic fine-grained alternation in other systems

- Anninos, Oliveira, Matzner, Phys. Rev. D 44, 1147 (1991): whether a kink–antikink collision ends in a
  bound state or in two solitons "depends 'fractally' on the impact velocity", explained by resonances
  with the internal shape mode. **[confirmed, OSTI record]**
- Farmer, PRL 55, 351 (1985): two kinds of behaviour can be so interwoven that it becomes "impossible to
  predict when a small change in parameters will cause a change in qualitative properties". **[confirmed,
  abstract on the author's institute page]**
- **[helper]**: Grebogi, McDonald, Ott, Yorke, Phys. Lett. A 99, 415 (1983) and Physica D 17, 125 (1985)
  (final-state sensitivity, uncertainty exponent, fractal basin boundaries); Lai & Winslow, PRL 72, 1640
  (1994) (riddled parameter space); Huisman & Weissing, Am. Nat. 157, 488 (2001) (winner of multispecies
  resource competition unpredictable, fractal basins in initial conditions).

## Reading of Part 2

- Vocabulary used by these fields for what E100–E102 see: mode competition, winner-takes-all, decay of an
  unstable state, passage-time (delay-time) statistics, macroscopic quantum fluctuations, noise-induced
  mode selection; for the deterministic side: final-state sensitivity, sensitive dependence on parameters,
  uncertainty exponent. "Chaos" is not justified without further evidence.
- Diagnostics those fields would compute, none done yet here: (a) the gap between the times at which the
  two competing levels reach the nonlinear stage, in units of the growth time, along the scan (flips
  should sit where it crosses zero); (b) the fraction of scan points whose branch changes under a
  perturbation ε of the parameter, as a function of ε (an exponent 1 means a finite set of switch points,
  below 1 means structure at all scales); (c) an ensemble over random seeds giving the probability of each
  branch and the distribution of the spin-down time.
- The search was not exhaustive; "not found" is not "does not exist".
