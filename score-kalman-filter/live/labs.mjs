// Shared by the deck, standalone viewer, and fallback renderer.
export const labs = {
  shape: {
    intro:'two-doors',short:'Two doors',title:'Can the average put you in the wrong place?',
    prompt:'Switch between one peak and two. Compare the chance of finding the target in the shaded strip.',
    method:'The green curve is a symmetric quartic density. The blue Gaussian gets its exact mean and variance from the green curve. The shaded strip extends 0.4 units either side of zero. Both probabilities are integrals over that same interval. The fourth moment provides a clue that the shapes differ.'
  },
  probe: {
    intro:'score',short:'Probe',title:'Which way is uphill?',
    prompt:'Move the probe across a peak. Watch the sign change.',
    method:'The orange tangent shows the slope of the density. Divide that slope by the density to get the score. At a peak the score changes from positive to negative. At a valley the change is reversed.'
  },
  balance: {
    intro:'gaussian-numbers',short:'Balance',title:'Where do the two scores cancel?',
    prompt:'Move the observation, then increase its noise. Watch the posterior peak and the zero crossing below.',
    method:'The orange line describes the observation. Low noise makes it steep. The green line describes the prior. Their sum crosses zero at the mean of the updated Gaussian, which is also its peak. This equivalence holds for the Gaussian example.'
  },
  score: {
    intro:'quartic-matrix',short:'Fit',title:'Can seven moments recover the curve?',
    prompt:'Switch the fit from quadratic to quartic. Which one can follow both peaks?',
    method:'Numerical integration gives us seven input moments for a known quartic density, including unit mass. The solver receives only those numbers. The dashed curve shows what the fitted score implies. The quartic fit can recover this particular family exactly up to numerical error. A small residual alone cannot guarantee a good fit to a different family.'
  },
  closure: {
    intro:'quartic-closure',short:'Closure',title:'Can the score supply a missing moment?',
    prompt:'Withhold the seventh and eighth moments. Use the fitted score to recover them, then change the tilt.',
    method:'The green values use only the first seven entries of the moment list and the fitted score. The comparison values come from separate numerical integration. Symmetry forces odd moments to vanish. A tilt exposes the sign of the seventh moment. The recurrence works here because the quartic family generated the inputs.'
  },
  update: {
    intro:'scalar-update',short:'Update',title:'Which door does the measurement favor?',
    prompt:'Move the reading from the left door to the right. Turn up the noise until both doors are plausible again.',
    method:'At each position, the blue score is the sum of the prior score and the likelihood score. Only two energy coefficients change. The posterior density and displayed probabilities use numerical integration for comparison. Controls always start from the same prior and apply the observation at most once.'
  },
  recovery: {
    intro:'posterior-recovery',short:'Recovery',title:'Does a solved equation guarantee a good estimate?',
    prompt:'Compare two ways of recovering a Gaussian mean. Change the reading and check which answer moves toward it.',
    method:'This is the counterexample in Appendix D, generalized to a movable reading. The prior and observation variances are both one. The analytic Gaussian solution uses the constant and linear Stein tests. Dropping the constant test and setting the unknown third moment to zero can give a wrong answer with zero equation residual. The paper uses analytic recovery for this case.'
  },
  track: {
    intro:'algorithm',short:'Track',title:'Follow one observation through the filter.',
    prompt:'Step through a scan, then skip the reading at scan 4. How does the uncertainty change?',
    method:'A scalar teaching example uses nonlinear drift, additive noise and eight fixed position readings. It integrates four centered moments with a frozen cubic score fit for closure. It uses Stein tests of degrees zero through three for recovery, then recenters all moments. This choice differs from the directional tests in the paper. The blue curve is a fitted score field. A cubic energy generally has no normalized density on the real line.'
  }
};
