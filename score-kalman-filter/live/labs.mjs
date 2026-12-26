// Shared by the deck, standalone viewer, and fallback renderer.
export const labs = {
  shape: {
    intro:'two-doors',short:'Two doors',title:'Can the average put you in the wrong place?',
    prompt:'Compare the shaded strip from −0.4 to 0.4. Choose One peak, then Two peaks. Do equal means and variances imply equal probabilities?',
    method:'The green quartic and blue Gaussian have the same mean and variance at each setting. Integrate both over the strip from −0.4 to 0.4. For Two peaks, those probabilities are 10.3% and 25.3%. The fourth moments below distinguish the two shapes.'
  },
  probe: {
    intro:'score',short:'Probe',title:'Which way is uphill?',
    prompt:'Choose Peak, then Valley. Both scores are zero. Choose Slope and multiply the heights by 5 to test whether the score changes.',
    method:'The orange tangent measures change in density per unit of position. Divide that slope by the height to get the score. At a peak the score changes from positive to negative. At a valley the change is reversed. Multiplying by five produces an unnormalized curve with the same score.'
  },
  balance: {
    intro:'gaussian-numbers',short:'Balance',title:'Where do the two scores cancel?',
    prompt:'Keep the reading at 1.20. Choose Precise, then Noisy. The posterior mean moves from 1.17 toward the prior mean of 0.50.',
    method:'The orange line describes the observation. Low noise makes it steep. The green line describes the prior. Their sum crosses zero at the mean of the updated Gaussian, which is also its peak. This equivalence holds for the Gaussian example.'
  },
  score: {
    intro:'quartic-matrix',short:'Fit',title:'Can seven moments recover the curve?',
    prompt:'Choose Quartic. Both fits solve their own equations. Only one drops the root mean square score error from 1.797 to zero.',
    method:'The quadratic fit uses moments through degree two. The quartic fit uses moments through degree six. Each minimizes its own score-matching objective. Since we know the reference curve, we can also measure the root mean square difference between its score and the fit under that curve. The quartic reproduces this example up to rounding. A small equation residual alone cannot certify that match.'
  },
  closure: {
    intro:'quartic-closure',short:'Closure',title:'Can the score supply a missing moment?',
    prompt:'Choose Recover both moments, then raise Tilt. The seventh moment starts at zero and grows as weight shifts to the right.',
    method:'The green values use only the first seven entries of the moment list and the fitted score. The comparison values come from separate numerical integration. Symmetry forces odd moments to vanish. A tilt exposes the sign of the seventh moment. The recurrence works here because the quartic family generated the inputs.'
  },
  update: {
    intro:'scalar-update',short:'Update',title:'Which door does the measurement favor?',
    prompt:'Choose Right door and raise the noise variance from 0.70 to 2.50. The probability on the right drops from 96.0% to 75.3%.',
    method:'At each position, the blue score is the sum of the prior score and the likelihood score. Only two energy coefficients change. The posterior density and displayed probabilities use numerical integration for comparison. Controls always start from the same prior and apply the observation at most once.'
  },
  recovery: {
    intro:'posterior-recovery',short:'Recovery',title:'Does a solved equation guarantee a good estimate?',
    prompt:'Choose Right, Center and Left. Compare the residuals of the retained equations with the error on the omitted constant test.',
    method:'This adapts Appendix D to a movable reading. The prior and observation variances are both one. The truncated equations omit the constant test and set the third moment to zero. Their residual can vanish even when the expected score fails the omitted test. The actual filter uses analytic recovery for a Gaussian.'
  },
  track: {
    intro:'algorithm',short:'Track',title:'Follow one observation through the filter.',
    prompt:'Advance to step 4, then choose Skip scan 4. Compare the variance with and without the reading of 0.43.',
    method:'This scalar example evolves the mean and three central moments through eight fixed readings. During prediction a cubic energy supplies a local score field for closure. A nonzero leading cubic term cannot define a normalized density on the full real line. Recovery uses test powers zero through three, including a constant test. The paper uses a different set of directional tests.'
  }
};
