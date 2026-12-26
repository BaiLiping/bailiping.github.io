const WIDTH = 1280;
const HEIGHT = 720;
const SERIF = "Georgia, 'Times New Roman', serif";
const SANS = "Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
const MONO = "'SFMono-Regular', Consolas, 'Liberation Mono', monospace";

const C = {
  paper: '#F7F5EF', panel: '#FFFEFB', ink: '#203129', muted: '#66756E', faint: '#66756E', rule: '#D8DED7',
  green: '#2F6B4F', soft: '#E7F0EA', blue: '#496E87', blueSoft: '#E7EEF3',
  rust: '#A94F2A', rustSoft: '#F5E8DF'
};

function tex(strings, ...values) {
  const source = String.raw(strings, ...values);
  return `<span class="math-tex math-inline">\\(${source}\\)</span>`;
}

function texBlock(strings, ...values) {
  const source = String.raw(strings, ...values);
  return `<span class="math-tex math-display">\\[${source}\\]</span>`;
}

function mathLines(...lines) {
  return lines.join('<br>');
}

function mathParagraphs(...paragraphs) {
  return paragraphs.join('<br><br>');
}

function muted(html) {
  return `<span style="color:${C.muted}">${html}</span>`;
}

function text(id, x, y, w, h, html, options = {}) {
  return {
    id,
    type: 'text',
    x,
    y,
    w,
    h,
    rotation: 0,
    opacity: options.opacity ?? 1,
    html,
    fontSize: options.fontSize ?? 20,
    fontFamily: options.fontFamily ?? SANS,
    fontWeight: options.fontWeight ?? 400,
    color: options.color ?? C.ink,
    align: options.align ?? 'left',
    valign: options.valign ?? 'top',
    lineHeight: options.lineHeight ?? 1.25,
    ...(options.letterSpacing !== undefined ? { letterSpacing: options.letterSpacing } : {}),
    ...(options.link ? { link: options.link } : {}),
    ...(options.fx ? { fx: options.fx } : {})
  };
}

function shape(id, shapeName, x, y, w, h, options = {}) {
  return {
    id,
    type: 'shape',
    shape: shapeName,
    x,
    y,
    w,
    h,
    fill: options.fill ?? 'none',
    stroke: options.stroke ?? 'none',
    strokeWidth: options.strokeWidth ?? 0,
    radius: options.radius ?? 0,
    rotation: options.rotation ?? 0,
    opacity: options.opacity ?? 1,
    ...(options.lineStart ? { lineStart: options.lineStart } : {}),
    ...(options.lineEnd ? { lineEnd: options.lineEnd } : {}),
    ...(options.fx ? { fx: options.fx } : {})
  };
}

function card(id, x, y, w, h, fill = C.panel, stroke = C.rule, radius = 14) {
  return shape(id, 'rect', x, y, w, h, { fill, stroke, strokeWidth: 1, radius });
}

function chrome(section, accent = C.green) {
  return [
    shape('chrome-rule', 'rect', 72, 669, 1136, 1, { fill: C.rule }),
    text('chrome-site', 72, 684, 300, 20, 'BAI LIPING · INFERENCE NOTES', {
      link: 'https://bailiping.com/',
      fontSize: 10,
      fontFamily: MONO,
      fontWeight: 750,
      color: C.faint,
      letterSpacing: 0.7
    }),
    text('chrome-section', 350, 684, 580, 20, section.toUpperCase(), {
      fontSize: 10,
      fontFamily: MONO,
      fontWeight: 800,
      color: accent,
      align: 'center',
      letterSpacing: 1.1
    }),
    text('chrome-index', 1032, 684, 176, 20, 'CONTENTS ↗', {
      fontSize: 10, fontFamily: MONO, color: C.green, align: 'right', link: 'overview'
    })
  ];
}

function heading(eyebrow, title, subtitle, accent = C.green, options = {}) {
  return [
    text('slide-eyebrow', 72, 35, 1110, 23, eyebrow.toUpperCase(), {
      fontSize: 11,
      fontFamily: MONO,
      fontWeight: 850,
      color: accent,
      letterSpacing: 1.55
    }),
    text('slide-title', 72, 70, 1136, options.titleHeight ?? 58, title, {
      fontSize: options.titleSize ?? 38,
      fontFamily: SERIF,
      fontWeight: 700,
      color: C.ink,
      lineHeight: 1.05
    }),
    ...(subtitle ? [text('slide-subtitle', 72, options.subtitleY ?? 129, 1136, options.subtitleHeight ?? 44, subtitle, {
      fontSize: options.subtitleSize ?? 16,
      color: C.muted,
      lineHeight: 1.35
    })] : [])
  ];
}

function panel(id, x, y, w, h, title, body, options = {}) {
  const accent = options.accent ?? C.green;
  return [
    card(`${id}-card`, x, y, w, h, options.fill ?? C.panel, options.stroke ?? C.rule, options.radius ?? 14),
    text(`${id}-title`, x + 18, y + 15, w - 36, options.titleHeight ?? 22, title, {
      fontSize: options.titleSize ?? 11,
      fontFamily: options.titleFamily ?? MONO,
      fontWeight: 850,
      color: accent,
      letterSpacing: options.letterSpacing ?? 0.65
    }),
    text(`${id}-body`, x + 18, y + (options.bodyY ?? 48), w - 36, h - (options.bodyY ?? 48) - 14, body, {
      fontSize: options.fontSize ?? 15,
      fontFamily: options.fontFamily ?? SANS,
      fontWeight: options.fontWeight ?? 400,
      color: options.color ?? C.ink,
      lineHeight: options.lineHeight ?? 1.42,
      align: options.align ?? 'left',
      valign: options.valign ?? 'top'
    })
  ];
}

function overviewSlide() {
  const elements = [
    shape('cover-accent', 'rect', 0, 0, 16, HEIGHT, { fill: C.green }),
    text('cover-eyebrow', 82, 62, 720, 26, 'VARIATIONAL INFERENCE / A FIELD GUIDE', {
      fontSize: 12,
      fontFamily: MONO,
      fontWeight: 850,
      color: C.green,
      letterSpacing: 1.7,
      fx: { enter: 'fade-up', order: 0 }
    }),
    text('cover-title', 80, 105, 735, 146, 'Variational<br><span style="color:#2F6B4F">inference.</span>', {
      fontSize: 67,
      fontFamily: SERIF,
      fontWeight: 700,
      lineHeight: 0.96,
      fx: { enter: 'fade-up', order: 1 }
    }),
    text('cover-subtitle', 82, 272, 690, 62, 'How much uncertainty do we lose when we replace a complex posterior with a simpler distribution?', {
      fontSize: 19,
      color: C.muted,
      lineHeight: 1.42
    })
  ];

  const topics = [
    ['01', 'The ELBO', 'bound the log evidence', C.green, C.soft, 'elbo'],
    ['02', 'Mean field', 'update one factor at a time', C.blue, C.blueSoft, 'mean-field'],
    ['03', 'EM', 'fit a Gaussian mixture', C.rust, C.rustSoft, 'em'],
    ['04', 'Gradient VI', 'estimate a gradient', C.green, C.soft, 'stochastic']
  ];
  topics.forEach(([number, name, detail, accent, soft, link], index) => {
    const x = 82 + (index % 2) * 360;
    const y = 372 + Math.floor(index / 2) * 102;
    elements.push(card(`cover-topic-${number}`, x, y, 338, 82, soft, accent, 14));
    elements.push(text(`cover-topic-number-${number}`, x + 16, y + 17, 42, 20, number, {
      fontSize: 11,
      fontFamily: MONO,
      fontWeight: 900,
      color: accent,
      link
    }));
    elements.push(text(`cover-topic-name-${number}`, x + 61, y + 12, 252, 27, name, {
      fontSize: 17,
      fontFamily: SERIF,
      fontWeight: 700,
      link
    }));
    elements.push(text(`cover-topic-detail-${number}`, x + 61, y + 45, 252, 21, detail, {
      fontSize: 12,
      fontFamily: MONO,
      fontWeight: 750,
      color: accent,
      link
    }));
  });

  elements.push(
    card('cover-objective-card', 842, 70, 366, 522, C.panel, C.rule, 22),
    text('cover-objective-label', 874, 103, 302, 23, 'THE OPTIMIZATION PROBLEM', {
      fontSize: 11,
      fontFamily: MONO,
      fontWeight: 850,
      color: C.green,
      align: 'center',
      letterSpacing: 1.25
    }),
    shape('cover-prior', 'ellipse', 904, 162, 150, 150, { fill: C.soft, stroke: C.green, strokeWidth: 2 }),
    shape('cover-family', 'ellipse', 996, 218, 150, 150, { fill: C.blueSoft, stroke: C.blue, strokeWidth: 2 }),
    text('cover-p-label', 916, 209, 88, 45, texBlock`p(z\mid x)`, {
      fontSize: 19,
      fontFamily: SERIF,
      fontWeight: 700,
      align: 'center',
      valign: 'middle'
    }),
    text('cover-q-label', 1040, 263, 72, 45, texBlock`q_\lambda(z)`, {
      fontSize: 18,
      fontFamily: SERIF,
      fontWeight: 700,
      align: 'center',
      valign: 'middle'
    }),
    shape('cover-arrow', 'line', 922, 400, 235, 2, { fill: C.rust, lineEnd: 'arrow', fx: { loop: { type: 'dash-march' } } }),
    text('cover-objective', 872, 427, 306, 84, texBlock`q_\star=\underset{q\in\mathcal Q}{\operatorname{arg\,min}}\;D_{\mathrm{KL}}\!\left(q(z)\,\Vert\,p(z\mid x)\right)`, {
      fontSize: 20,
      fontFamily: SERIF,
      fontWeight: 700,
      align: 'center',
      valign: 'middle'
    }),
    text('cover-objective-note', 875, 519, 300, 53, 'Find the member of the family with the smallest reverse KL.', {
      fontSize: 15,
      color: C.muted,
      align: 'center'
    }),
    ...chrome('Overview', C.green)
  );

  return {
    id: 'overview',
    background: C.paper,
    transition: 'none',
    notes: 'Open with the variational move: choose a tractable family and optimize the best member. The four cards link to the ELBO, mean-field inference, the EM introduction, and stochastic-gradient VI. Preview that the EM experiment will expose each coordinate update.',
    elements
  };
}

function problemSlide() {
  const elements = [
    ...heading('01 · The inference problem', 'The obstacle is the normalizing constant.', `We observe ${tex`x`}. How likely is each hidden explanation ${tex`z`}?`, C.blue),
    card('problem-equation-card', 72, 180, 1136, 122, C.blueSoft, C.blue, 16),
    text('problem-equation-label', 96, 201, 190, 20, 'BAYES’ RULE', {
      fontSize: 10,
      fontFamily: MONO,
      fontWeight: 900,
      color: C.blue,
      letterSpacing: 1
    }),
    text('problem-equation', 284, 200, 870, 82, texBlock`p(z\mid x)=\frac{p(x,z)}{p(x)},\qquad p(x)=\int p(x,z)\,dz`, {
      fontSize: 27,
      fontFamily: SERIF,
      fontWeight: 700,
      align: 'center',
      valign: 'middle'
    }),
    ...panel('problem-known', 72, 334, 354, 238, 'WHAT WE CAN USUALLY EVALUATE', mathParagraphs(
      tex`\log p(x,z)`,
      muted('The log joint evaluates one candidate explanation.'),
      'In a mixture, evaluate one point under one component.'
    ), { accent: C.green, fill: C.soft, stroke: C.green, fontSize: 16.5, lineHeight: 1.4 }),
    ...panel('problem-hard', 463, 334, 354, 238, 'WHAT BLOCKS EXACT INFERENCE', mathParagraphs(
      tex`\log p(x)=\log\int p(x,z)\,dz`,
      muted('The evidence sums or integrates over all explanations.'),
      `With ${tex`m`} coupled binary labels, direct enumeration visits ${tex`2^m`} states.`
    ), { accent: C.rust, fill: C.rustSoft, stroke: C.rust, fontSize: 16.5, lineHeight: 1.4 }),
    ...panel('problem-move', 854, 334, 354, 238, 'THE VARIATIONAL SUBSTITUTE', mathParagraphs(
      tex`q_\lambda(z)\in\mathcal Q`,
      muted('Choose a normalized distribution that we can evaluate and sample.'),
      'Fit its parameters by optimizing a lower bound.'
    ), { accent: C.green, fill: C.soft, stroke: C.green, fontSize: 16.5, lineHeight: 1.4 }),
    card('problem-boundary', 72, 600, 1136, 42, C.panel, C.rule, 10),
    text('problem-boundary-copy', 92, 609, 1096, 25, `The family ${tex`\mathcal Q`} sets the best possible fit. The optimizer determines which fit we actually find.`, {
      fontSize: 15,
      color: C.muted,
      align: 'center',
      valign: 'middle'
    }),
    ...chrome('The inference problem', C.blue)
  ];
  return {
    id: 'problem',
    background: C.paper,
    transition: 'none',
    notes: 'Separate the easy-to-evaluate joint from the hard evidence integral. Stress that variational inference is not one approximation: the family, divergence, and optimizer all matter.',
    elements
  };
}

function elboSlide() {
  const elements = [
    ...heading('02 · Objective', 'A tighter bound means a smaller KL gap.', 'The evidence lower bound (ELBO) avoids the normalizing constant. The gap is a Kullback–Leibler (KL) divergence.', C.green),
    card('elbo-main-card', 72, 180, 1136, 142, C.soft, C.green, 16),
    text('elbo-main-label', 96, 201, 230, 20, 'THE CENTRAL IDENTITY', {
      fontSize: 10,
      fontFamily: MONO,
      fontWeight: 900,
      color: C.green,
      letterSpacing: 1
    }),
    text('elbo-main-formula', 96, 226, 1088, 80, texBlock`\log p(x)=\mathcal L(q)+D_{\mathrm{KL}}\!\left(q(z)\,\Vert\,p(z\mid x)\right)`, {
      fontSize: 30,
      fontFamily: SERIF,
      fontWeight: 700,
      align: 'center',
      valign: 'middle'
    }),
    ...panel('elbo-bound', 72, 347, 552, 219, 'A · BOUND THE LOG EVIDENCE', mathParagraphs(
      tex`\mathcal L(q)=\mathbb E_q[\log p(x,z)-\log q(z)]`,
      `${tex`D_{\mathrm{KL}}\ge 0`} implies ${tex`\mathcal L(q)\le\log p(x)`}.`,
      muted('Equality requires a posterior match almost everywhere.')
    ), { accent: C.green, fill: C.soft, stroke: C.green, fontSize: 16, lineHeight: 1.46 }),
    ...panel('elbo-project', 656, 347, 552, 219, 'B · FIT THE APPROXIMATION', mathParagraphs(
      tex`q_\star=\underset{q\in\mathcal Q}{\operatorname{arg\,max}}\;\mathcal L(q)`,
      tex`\phantom{q_\star}=\underset{q\in\mathcal Q}{\operatorname{arg\,min}}\;D_{\mathrm{KL}}(q\Vert p)`,
      muted('For a fixed model and dataset, the log evidence stays constant.')
    ), { accent: C.blue, fill: C.blueSoft, stroke: C.blue, fontSize: 16, lineHeight: 1.37 }),
    card('elbo-caution', 72, 588, 1136, 50, C.rustSoft, C.rust, 11),
    text('elbo-caution-copy', 94, 599, 1092, 27, 'A gain of one nat in the ELBO cuts reverse KL by one nat. The remaining gap is usually unknown.', {
      fontSize: 14,
      color: C.rust,
      align: 'center',
      valign: 'middle'
    }),
    ...chrome('The ELBO', C.green)
  ];
  return {
    id: 'elbo',
    background: C.paper,
    transition: 'none',
    notes: 'With the data and model fixed, ELBO differences measure reverse-KL differences even across families. The absolute gap still requires the log evidence.',
    elements
  };
}

function equationSheetSlide({ id, eyebrow, title, context, panels, accent, soft, notes }) {
  const elements = [
    ...heading(`${eyebrow} · equation sheet`, title, context, accent, { titleSize: 35, subtitleSize: 16, subtitleHeight: 39 })
  ];
  panels.forEach((item, index) => {
    const col = index % 2;
    const row = Math.floor(index / 2);
    const x = 72 + col * 576;
    const y = 180 + row * 225;
    elements.push(...panel(`${id}-panel-${index + 1}`, x, y, 552, 205, `${index + 1} · ${item.title}`, item.body, {
      accent,
      fill: index === 3 ? soft : C.panel,
      stroke: index === 3 ? accent : C.rule,
      fontFamily: item.fontFamily ?? SERIF,
      fontSize: item.fontSize ?? 16.5,
      lineHeight: item.lineHeight ?? 1.46,
      bodyY: 46,
      titleSize: 11
    }));
  });
  elements.push(...chrome(`${eyebrow} · equations`, accent));
  return { id, background: C.paper, transition: 'none', notes, elements };
}

function elboEquationsSlide() {
  return equationSheetSlide({
    id: 'elbo-equations',
    eyebrow: 'The ELBO',
    title: 'Jensen’s inequality gives the lower bound.',
    context: `For this derivation, assume ${tex`q`} and the posterior have the same support and all expectations exist.`,
    accent: C.green,
    soft: C.soft,
    panels: [
      { title: 'Insert the variational density', body: mathParagraphs(
        tex`\log p(x)=\log\int p(x,z)\,dz`,
        tex`\phantom{\log p(x)}=\log\int q(z)\frac{p(x,z)}{q(z)}\,dz`
      ) },
      { title: 'Apply Jensen’s inequality', body: mathParagraphs(
        tex`\log p(x)\ge\mathbb E_q\!\left[\log\frac{p(x,z)}{q(z)}\right]`,
        tex`\mathcal L(q)=\mathbb E_q[\log p(x,z)]+\mathsf H[q]`,
        muted(`where ${tex`\mathsf H[q]=-\mathbb E_q[\log q(z)]`}.`)
      ) },
      { title: 'Expose fit and regularization', body: mathParagraphs(
        tex`\mathcal L(q)=\mathbb E_q[\log p(x\mid z)]-D_{\mathrm{KL}}\!\left(q(z)\Vert p(z)\right)`,
        muted('Expected data fit is balanced against departure from the prior.')
      ), fontSize: 16 },
      { title: 'Recover the exact gap', body: mathParagraphs(
        tex`D_{\mathrm{KL}}\!\left(q(z)\Vert p(z\mid x)\right)=\log p(x)-\mathcal L(q)`,
        tex`\mathcal L(q)=\log p(x)\iff q(z)=p(z\mid x)\;\text{a.e.}`
      ), fontSize: 15.5 }
    ],
    notes: 'The first equality with a density ratio requires q to cover the posterior. With narrower support that expectation can be smaller than the evidence. The KL identity still applies whenever reverse KL is finite.'
  });
}

function meanFieldSlide() {
  const elements = [
    ...heading('03 · Structured families', 'Mean field makes blocks independent.', 'Only the approximation assumes independence. The posterior can still couple the blocks.', C.blue),
    card('mf-factor-card', 72, 180, 1136, 122, C.blueSoft, C.blue, 16),
    text('mf-factor-label', 96, 200, 190, 20, 'FAMILY', { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: C.blue, letterSpacing: 1 }),
    text('mf-factor-formula', 266, 197, 918, 84, texBlock`q(z)=\prod_{i=1}^{m}q_i(z_i)`, { fontSize: 30, fontFamily: SERIF, fontWeight: 700, align: 'center', valign: 'middle' }),
    ...panel('mf-update', 72, 318, 552, 246, 'THE COORDINATE OPTIMUM', mathParagraphs(
      tex`\log q_i^\star(z_i)=\mathbb E_{q_{-i}}[\log p(x,z)]+\text{constant}`,
      muted(`Freeze ${tex`q_{-i}=\prod_{j\ne i}q_j`}. Exponentiate the expected log joint and normalize.`),
      '<b>Conjugate exponential-family models</b> often make this update analytic.'
    ), { accent: C.green, fill: C.soft, stroke: C.green, fontSize: 17, lineHeight: 1.42 }),
    ...panel('mf-cost', 656, 318, 552, 246, 'THE STRUCTURAL COST', mathParagraphs(
      tex`q(z_a,z_b)=q_a(z_a)q_b(z_b)`,
      muted('Consider a bivariate Gaussian posterior with unit variances and correlation 0.8.'),
      'At the reverse-KL optimum, each factor has variance <b>0.36</b>. Its exact marginal variance is <b>1</b>.'
    ), { accent: C.rust, fill: C.rustSoft, stroke: C.rust, fontSize: 17, lineHeight: 1.42 }),
    card('mf-observe', 72, 580, 1136, 64, C.panel, C.rule, 12),
    text('mf-observe-copy', 94, 593, 1092, 39, `For this Gaussian, the optimal factor variance is ${tex`1-\rho^2`}. <a href="/variational-inference-em-slides/#gaussian">Explore the derivation and experiment ↗</a>`, { fontSize: 16, color: C.muted, align: 'center', valign: 'middle' }),
    ...chrome('Mean-field inference', C.blue)
  ];
  return {
    id: 'mean-field',
    background: C.paper,
    transition: 'none',
    notes: 'For a Gaussian target with precision matrix Λ, each optimal factor variance is the reciprocal of the corresponding diagonal precision. With unit marginal variances and correlation 0.8 this gives 1 − 0.8² = 0.36. Grouping dependent variables in one factor can retain their dependence.',
    elements
  };
}

function caviSlide() {
  const elements = [
    ...heading('04 · Coordinate ascent', 'Update one factor at a time.', 'Coordinate ascent variational inference (CAVI) uses the newest factors at each step.', C.green),
    card('cavi-flow-card', 72, 178, 1136, 204, C.panel, C.rule, 16)
  ];
  const steps = [
    ['1', 'INITIALIZE', tex`q_1,\ldots,q_m`, C.blue, C.blueSoft],
    ['2', 'EXPECT', tex`\mathbb E_{q_{-i}}[\log p(x,z)]`, C.green, C.soft],
    ['3', 'NORMALIZE', tex`q_i\leftarrow q_i^\star`, C.rust, C.rustSoft],
    ['4', 'CHECK', tex`\Delta\mathcal L`, C.green, C.soft]
  ];
  steps.forEach(([number, title, body, accent, soft], index) => {
    const x = 92 + index * 278;
    elements.push(card(`cavi-step-${index}`, x, 207, 246, 142, soft, accent, 12));
    elements.push(text(`cavi-step-number-${index}`, x + 14, 222, 30, 20, number, { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: accent }));
    elements.push(text(`cavi-step-title-${index}`, x + 48, 219, 177, 22, title, { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: accent, letterSpacing: 0.8 }));
    elements.push(text(`cavi-step-body-${index}`, x + 16, 263, 214, 58, body, { fontSize: 17, fontFamily: SERIF, fontWeight: 700, align: 'center', valign: 'middle' }));
    if (index < steps.length - 1) elements.push(shape(`cavi-arrow-${index}`, 'line', x + 246, 278, 31, 2, { fill: C.faint, lineEnd: 'arrow' }));
  });
  elements.push(
    ...panel('cavi-guarantee', 72, 414, 552, 174, 'THE GUARANTEE', mathParagraphs(
      tex`\mathcal L(q^{(t+1)})\ge\mathcal L(q^{(t)})`,
      'An exact update cannot lower the ELBO.',
      muted('A finite upper bound ensures the ELBO values converge.')
    ), { accent: C.green, fill: C.soft, stroke: C.green, fontSize: 15.5, lineHeight: 1.43 }),
    ...panel('cavi-limit', 656, 414, 552, 174, 'THE LIMIT', 'The ELBO need not be jointly concave in all factors.<br><br>Different starts can reach different stationary points, including suboptimal ones.', { accent: C.rust, fill: C.rustSoft, stroke: C.rust, fontSize: 15.5, lineHeight: 1.46 }),
    card('cavi-practice', 72, 610, 1136, 30, C.rustSoft, C.rust, 9),
    text('cavi-practice-copy', 92, 614, 1096, 20, 'Compare several starts using the same data and model.', { fontSize: 13, fontFamily: MONO, fontWeight: 850, color: C.rust, align: 'center', valign: 'middle' }),
    ...chrome('Coordinate-ascent VI', C.green)
  );
  return {
    id: 'cavi',
    background: C.paper,
    transition: 'none',
    notes: 'Walk left to right through a CAVI sweep. Distinguish monotone improvement from global optimality, and recommend cached sufficient statistics plus multiple initializations.',
    elements
  };
}

function klDirectionSlide() {
  const elements = [
    ...heading('05 · Divergence geometry', 'Which distribution sets the penalty?', 'The distribution on the left of the KL divergence supplies the averaging weights.', C.rust),
    ...panel('kl-reverse', 72, 182, 552, 302, 'REVERSE KL · STANDARD VI', mathParagraphs(
      tex`D_{\mathrm{KL}}(q\Vert p)=\mathbb E_q\!\left[\log\frac{q(z)}{p(z\mid x)}\right]`,
      '<b>Average under the approximation.</b> Mass in a low-posterior valley is costly.<br><br>A single Gaussian may concentrate on one of two well-separated peaks.',
      muted('The fitted mode can depend on initialization.')
    ), { accent: C.green, fill: C.soft, stroke: C.green, fontSize: 18, lineHeight: 1.4 }),
    ...panel('kl-forward', 656, 182, 552, 302, 'FORWARD KL · MASS COVERING', mathParagraphs(
      tex`D_{\mathrm{KL}}(p\Vert q)=\mathbb E_p\!\left[\log\frac{p(z\mid x)}{q(z)}\right]`,
      '<b>Average under the posterior.</b> Missing a high-probability region is costly.<br><br>An unrestricted Gaussian fit matches the posterior mean and covariance when these exist and the covariance is nonsingular.',
      muted('These moments can be hard to compute.')
    ), { accent: C.blue, fill: C.blueSoft, stroke: C.blue, fontSize: 18, lineHeight: 1.4 }),
    card('kl-zero-card', 72, 512, 1136, 126, C.panel, C.rule, 14),
    text('kl-zero-label', 96, 534, 230, 20, 'WHEN KL IS INFINITE', { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: C.rust, letterSpacing: 1 }),
    text('kl-zero-copy', 96, 567, 1088, 48, `If a region has positive probability under ${tex`q`} and zero under ${tex`p`}, reverse KL is infinite. Swap the roles for forward KL.`, { fontSize: 16.5, fontFamily: SERIF, fontWeight: 650, align: 'center', valign: 'middle' }),
    ...chrome('KL direction', C.rust)
  ];
  return {
    id: 'kl-direction',
    background: C.paper,
    transition: 'none',
    notes: 'Avoid presenting mode-seeking and mass-covering as universal laws. Tie each intuition to a restricted family, and state why the forward-KL expectation is usually unavailable.',
    elements
  };
}

function emIntroSlide() {
  const elements = [
    ...heading('06 · EM · experiment introduction', 'EM alternates between labels and parameters.', 'Expectation–maximization (EM) learns two Gaussian means and their weights in this example.', C.rust),
    card('em-objective-card', 72, 180, 1136, 116, C.rustSoft, C.rust, 16),
    text('em-objective-label', 96, 201, 220, 20, 'THE SAME ELBO', { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: C.rust, letterSpacing: 1 }),
    text('em-objective', 252, 203, 932, 76, texBlock`\mathcal L(q,\theta)=\mathbb E_q[\log p(x,z\mid\theta)]+\mathsf H[q]\le\log p(x\mid\theta)`, { fontSize: 25, fontFamily: SERIF, fontWeight: 700, align: 'center', valign: 'middle' }),
    ...panel('em-estep', 72, 326, 552, 190, 'E-STEP · CLOSE THE GAP', mathParagraphs(
      tex`q^{(t)}(z)=p(z\mid x,\theta^{(t)})`,
      'Each point gets a probability of belonging to each component.',
      muted(`The bound becomes tight at ${tex`\theta^{(t)}`}.`)
    ), { accent: C.blue, fill: C.blueSoft, stroke: C.blue, fontSize: 16, lineHeight: 1.46 }),
    ...panel('em-mstep', 656, 326, 552, 190, 'M-STEP · RAISE THE BOUND', mathParagraphs(
      tex`\theta^{(t+1)}=\underset{\theta}{\operatorname{arg\,max}}\;\mathcal L(q^{(t)},\theta)`,
      'Refit the means and weights with those probabilities fixed.',
      muted('The observed-data likelihood cannot decrease.')
    ), { accent: C.green, fill: C.soft, stroke: C.green, fontSize: 16, lineHeight: 1.46 }),
    card('em-watch-card', 72, 544, 1136, 94, C.panel, C.rust, 13),
    text('em-watch-label', 94, 565, 160, 20, 'WATCH NEXT', { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: C.rust, letterSpacing: 1 }),
    text('em-watch-copy', 250, 557, 932, 58, 'First predict which points will change color. After the E-step, the ELBO equals the log likelihood. After the M-step, the gap can reopen.', { fontSize: 16, lineHeight: 1.44, valign: 'middle' }),
    ...chrome('EM · concept', C.rust)
  ];
  return {
    id: 'em',
    background: C.paper,
    transition: 'none',
    notes: 'Introduce EM as coordinate ascent on a variational free-energy bound. The next slide is the live Gaussian-mixture experiment. Ask the audience to predict whether ambiguous points will move the means or the weights more strongly.',
    elements
  };
}

const LIVE_BOUNDS = { x: 72, y: 180, width: 1136, height: 475 };

function emFallback() {
  const {x, y, width: w, height: h} = LIVE_BOUNDS;
  return [{id:'fallback', type:'image', x, y, w, h, src:'fallback/em.png', fit:'contain',
    alt:'Before the first E-step all 48 synthetic points have equal responsibilities. The log likelihood is −115.76 and the ELBO is −216.90.'}];
}

function emLiveSlide() {
  return {
    id: 'em-live',
    background: C.paper,
    transition: 'none',
    notes: 'Click E-step to close the gap, then M-step to change the means and weights. Lower the separation to 1.2 and repeat. More points are ambiguous after E. Run up to 40 cycles and distinguish the tolerance from the iteration cap.',
    elements: [
      text('live-eyebrow', 72, 35, 1110, 23, 'EM · LIVE EXPERIMENT', { fontSize: 11, fontFamily: MONO, fontWeight: 800, color: C.rust, letterSpacing: 1.3 }),
      text('live-title', 72, 70, 1136, 58, 'EM alternates between labels and parameters.', { fontSize: 38, fontFamily: SERIF, fontWeight: 700, lineHeight: 1.05 }),
      text('live-prompt', 72, 129, 1136, 44, 'Click E-step, then M-step. Watch the KL gap and the two means. Lower separation to 1.2 and repeat.', { fontSize: 16, color: C.muted }),
      ...emFallback(),
      shape('live-demo-mount', 'rect', LIVE_BOUNDS.x, LIVE_BOUNDS.y, LIVE_BOUNDS.width, LIVE_BOUNDS.height, { fill: 'rgba(255,255,255,0)', stroke: 'rgba(255,255,255,0)', strokeWidth: 0, opacity: 0 }),
      ...chrome('EM · live', C.rust)
    ]
  };
}

function emEquationsSlide() {
  return equationSheetSlide({
    id: 'em-equations',
    eyebrow: 'EM for a Gaussian mixture',
    title: 'Soft counts determine the new mixture.',
    context: `Both components share ${tex`\sigma=0.72`}. ${tex`p(x_n\mid\theta)=\sum_{k=1}^{2}\pi_k\mathcal N(x_n\mid\mu_k,\sigma^2)`}, ${tex`\pi_k>0`}, ${tex`\sum_k\pi_k=1`}.`,
    accent: C.rust,
    soft: C.rustSoft,
    panels: [
      { title: 'Latent assignments', body: mathParagraphs(
        tex`z_n\in\{1,2\}`,
        tex`p(x,z\mid\theta)=\prod_{n=1}^{N}\prod_{k=1}^{2}\left[\pi_k\mathcal N(x_n\mid\mu_k,\sigma^2)\right]^{\mathbb I[z_n=k]}`
      ), fontSize: 15 },
      { title: 'E-step responsibilities', body: mathParagraphs(
        tex`r_{nk}=q(z_n=k)`,
        tex`r_{nk}=\frac{\pi_k\mathcal N(x_n\mid\mu_k,\sigma^2)}{\sum_{j=1}^{2}\pi_j\mathcal N(x_n\mid\mu_j,\sigma^2)}`
      ), fontSize: 15.5 },
      { title: 'M-step sufficient statistics', body: mathParagraphs(
        tex`N_k=\sum_{n=1}^{N}r_{nk}`,
        mathLines(tex`\pi_k^{\mathrm{new}}=\frac{N_k}{N}`, tex`\mu_k^{\mathrm{new}}=\frac{1}{N_k}\sum_{n=1}^{N}r_{nk}x_n`)
      ), fontSize: 16 },
      { title: 'Monotone observed likelihood', body: mathParagraphs(
        tex`\ell(\theta)=\sum_{n=1}^{N}\log\sum_{k=1}^{2}\pi_k\mathcal N(x_n\mid\mu_k,\sigma^2)`,
        tex`\ell(\theta^{(t+1)})\ge\ell(\theta^{(t)})`,
        muted('Monotone ascent can still converge to a local optimum or saddle point.')
      ), fontSize: 16 }
    ],
    notes: 'Tie each equation to the preceding interaction: point colors are r_nk, weighted counts are N_k, and the mean markers are weighted averages. The shared variance is fixed in the demo to prevent variance collapse and isolate the alternating logic.'
  });
}

function stochasticSlide() {
  const elements = [
    ...heading('07 · Gradient estimators', 'Estimate gradients from samples.', `Let ${tex`f_\lambda(z)=\log p(x,z)-\log q_\lambda(z)`}. Both estimators require a valid exchange of differentiation and integration.`, C.green),
    card('stochastic-objective-card', 72, 180, 1136, 112, C.soft, C.green, 16),
    text('stochastic-objective-label', 96, 200, 220, 20, 'OPTIMIZE PARAMETERS', { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: C.green, letterSpacing: 1 }),
    text('stochastic-objective', 268, 201, 916, 72, texBlock`\lambda_\star=\underset{\lambda}{\operatorname{arg\,max}}\;\mathbb E_{q_\lambda(z)}[\log p(x,z)-\log q_\lambda(z)]`, { fontSize: 24, fontFamily: SERIF, fontWeight: 700, align: 'center', valign: 'middle' }),
    ...panel('stochastic-pathwise', 72, 322, 552, 230, 'PATHWISE / REPARAMETERIZATION GRADIENT', mathParagraphs(
      tex`\varepsilon\sim p(\varepsilon),\quad g_\lambda(\varepsilon)\sim q_\lambda`,
      tex`\nabla_\lambda\mathcal L=\mathbb E_\varepsilon[\nabla_\lambda f_\lambda(g_\lambda(\varepsilon))]`,
      muted(`For a Gaussian, set ${tex`z=\mu+\sigma\varepsilon`} with standard normal noise. Differentiate through the draw.`)
    ), { accent: C.green, fill: C.soft, stroke: C.green, fontSize: 17, lineHeight: 1.4 }),
    ...panel('stochastic-score', 656, 322, 552, 230, 'SCORE-FUNCTION GRADIENT', mathParagraphs(
      tex`\mathbb E_{q_\lambda}[\nabla_\lambda\log q_\lambda(z)]=0`,
      tex`\nabla_\lambda\mathcal L=\mathbb E_{q_\lambda}[f_\lambda(z)\nabla_\lambda\log q_\lambda(z)]`,
      muted('Works for discrete samples with fixed support. Subtracting a constant baseline can reduce variance.')
    ), { accent: C.blue, fill: C.blueSoft, stroke: C.blue, fontSize: 17, lineHeight: 1.4 }),
    card('stochastic-scale', 72, 580, 1136, 58, C.panel, C.rule, 11),
    text('stochastic-scale-copy', 94, 591, 1092, 34, `For a uniform batch of ${tex`B`} out of ${tex`N`} observations, multiply the sum of all local ELBO terms by ${tex`N/B`}. Count global terms once.`, { fontSize: 16, color: C.muted, align: 'center', valign: 'middle' }),
    ...chrome('Stochastic VI', C.green)
  ];
  return {
    id: 'stochastic',
    background: C.paper,
    transition: 'none',
    notes: 'Contrast pathwise and score-function gradients. Explain that stochastic VI shifts difficulty from closed-form expectations to gradient variance, minibatch scaling, and optimization stability.',
    elements
  };
}

function diagnosticsSlide() {
  const elements = [
    ...heading('08 · Diagnostics', 'Check optimization, uncertainty and prediction.', 'An objective trace answers only the first of these questions.', C.rust)
  ];
  const checks = [
    ['OPTIMIZATION', 'Did the solver find a good point?', 'Compare ELBO traces and gradient norms across several starts.', C.green, C.soft],
    ['APPROXIMATION', 'Can the family express the posterior?', 'Try a richer family and compare marginal variances and correlations.', C.blue, C.blueSoft],
    ['MODEL', 'Does the posterior predict useful data?', 'Simulate observations and compare them with held-out data.', C.rust, C.rustSoft]
  ];
  checks.forEach(([label, question, tools, accent, soft], index) => {
    const x = 72 + index * 391;
    elements.push(card(`diag-${index}`, x, 184, 354, 292, soft, accent, 15));
    elements.push(text(`diag-${index}-label`, x + 20, 204, 314, 22, label, { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: accent, letterSpacing: 0.9, align: 'center' }));
    elements.push(text(`diag-${index}-question`, x + 24, 250, 306, 70, question, { fontSize: 22, fontFamily: SERIF, fontWeight: 700, align: 'center', lineHeight: 1.2 }));
    elements.push(shape(`diag-${index}-rule`, 'rect', x + 44, 340, 266, 1, { fill: accent }));
    elements.push(text(`diag-${index}-tools`, x + 30, 369, 294, 76, tools, { fontSize: 16, color: C.muted, align: 'center', lineHeight: 1.48 }));
  });
  elements.push(
    card('diag-warning', 72, 506, 1136, 130, C.panel, C.rust, 14),
    text('diag-warning-label', 96, 528, 212, 20, 'A CONCRETE CHECK', { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: C.rust, letterSpacing: 1 }),
    text('diag-warning-copy', 94, 558, 1092, 55, `In the Gaussian example, even perfect optimization returns variance 0.36. To recover variance 1 and correlation 0.8, allow a full covariance.`, { fontSize: 17, fontFamily: SERIF, fontWeight: 650, align: 'center', valign: 'middle', lineHeight: 1.38 }),
    ...chrome('Diagnostics', C.rust)
  );
  return {
    id: 'diagnostics',
    background: C.paper,
    transition: 'none',
    notes: 'Use the three columns as a debugging order: optimizer, variational family, then model. A noisy gradient estimate can fall even as optimization progresses. Check the result using independent simulations.',
    elements
  };
}

function connectionsSlide() {
  const rows = [
    ['EM', 'model parameters', 'exact E-step posterior', 'maximize the expected log joint', C.rust, C.rustSoft],
    ['CAVI', 'factor densities', 'mean-field or structured', 'analytic coordinate updates', C.blue, C.blueSoft],
    ['Amortized VI', 'inference-network weights', 'shared across observations', 'stochastic gradients', C.green, C.soft],
    ['Laplace', 'mode and curvature', 'local Gaussian', 'optimization plus Hessian', C.green, C.soft],
    ['MCMC', 'samples', 'stationary target', 'apply an ergodic Markov kernel', C.rust, C.rustSoft]
  ];
  const elements = [
    ...heading('09 · Connections', 'What does each method produce?', 'The same model may call for a point estimate, an approximate distribution or a sample.', C.green),
    card('connections-table', 72, 180, 1136, 430, C.panel, C.rule, 16),
    text('connections-h-method', 92, 202, 168, 20, 'METHOD', { fontSize: 9.5, fontFamily: MONO, fontWeight: 900, color: C.faint }),
    text('connections-h-object', 284, 202, 224, 20, 'OBJECT', { fontSize: 9.5, fontFamily: MONO, fontWeight: 900, color: C.faint }),
    text('connections-h-family', 536, 202, 252, 20, 'APPROXIMATION / TARGET', { fontSize: 9.5, fontFamily: MONO, fontWeight: 900, color: C.faint }),
    text('connections-h-update', 822, 202, 344, 20, 'PRIMARY UPDATE', { fontSize: 9.5, fontFamily: MONO, fontWeight: 900, color: C.faint })
  ];
  rows.forEach(([method, object, family, update, accent, soft], index) => {
    const y = 238 + index * 70;
    elements.push(card(`connections-row-${index}`, 88, y, 1104, 56, soft, accent, 9));
    elements.push(text(`connections-method-${index}`, 106, y + 15, 150, 26, method, { fontSize: 15.5, fontFamily: SERIF, fontWeight: 700, color: accent, valign: 'middle' }));
    elements.push(text(`connections-object-${index}`, 284, y + 14, 224, 28, object, { fontSize: 15, fontWeight: 650, valign: 'middle' }));
    elements.push(text(`connections-family-${index}`, 536, y + 14, 252, 28, family, { fontSize: 15, color: C.muted, valign: 'middle' }));
    elements.push(text(`connections-update-${index}`, 822, y + 14, 344, 28, update, { fontSize: 15, color: C.muted, valign: 'middle' }));
  });
  elements.push(
    card('connections-note', 72, 626, 1136, 34, C.soft, C.green, 9),
    text('connections-note-copy', 92, 631, 1096, 23, 'Amortized VI learns a function that predicts the variational parameters for each observation.', { fontSize: 13, fontFamily: MONO, fontWeight: 800, color: C.green, align: 'center', valign: 'middle' }),
    ...chrome('Connections', C.green)
  );
  return {
    id: 'connections',
    background: C.paper,
    transition: 'none',
    notes: 'Use the table to prevent method names from collapsing into one category. EM and CAVI optimize bounds; amortized VI shares an inference map; Laplace is a local Gaussian construction; MCMC targets samples.',
    elements
  };
}

function summarySlide() {
  const elements = [
    ...heading('10 · Synthesis', 'Four choices define the approximation.', 'State the target and assumptions before interpreting a fitted distribution.', C.green)
  ];
  const choices = [
    ['1', 'TARGET', tex`p(z\mid x)`, 'Which posterior or marginal?', C.blue, C.blueSoft],
    ['2', 'FAMILY', tex`q_\lambda\in\mathcal Q`, 'Which dependencies can it retain?', C.green, C.soft],
    ['3', 'OBJECTIVE', tex`\mathcal L(q)`, 'Which mismatch is penalized?', C.rust, C.rustSoft],
    ['4', 'OPTIMIZER', tex`\lambda\leftarrow\lambda+\Delta`, 'How sensitive is the fit to initialization?', C.green, C.soft]
  ];
  choices.forEach(([number, label, formula, question, accent, soft], index) => {
    const x = 72 + index * 284;
    elements.push(card(`summary-choice-${index}`, x, 184, 264, 244, soft, accent, 15));
    elements.push(text(`summary-number-${index}`, x + 20, 204, 34, 22, number, { fontSize: 11, fontFamily: MONO, fontWeight: 900, color: accent }));
    elements.push(text(`summary-label-${index}`, x + 58, 202, 182, 24, label, { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: accent, letterSpacing: 0.8 }));
    elements.push(text(`summary-formula-${index}`, x + 20, 252, 224, 66, formula, { fontSize: 19, fontFamily: SERIF, fontWeight: 700, align: 'center', valign: 'middle' }));
    elements.push(shape(`summary-rule-${index}`, 'rect', x + 34, 338, 196, 1, { fill: accent }));
    elements.push(text(`summary-question-${index}`, x + 26, 360, 212, 48, question, { fontSize: 15, color: C.muted, align: 'center', lineHeight: 1.35 }));
    if (index < choices.length - 1) elements.push(shape(`summary-arrow-${index}`, 'line', x + 264, 306, 20, 2, { fill: C.faint, lineEnd: 'arrow' }));
  });
  elements.push(
    card('summary-three-card', 72, 462, 1136, 174, C.panel, C.rule, 14),
    text('summary-three-label', 96, 483, 190, 20, 'THREE LAST CHECKS', { fontSize: 10, fontFamily: MONO, fontWeight: 900, color: C.green, letterSpacing: 1 }),
    text('summary-three-a', 96, 524, 330, 72, '<b>Bound</b><br><span style="color:#66756E">Did the optimization improve?</span>', { fontSize: 17, fontFamily: SERIF, lineHeight: 1.5, align: 'center' }),
    text('summary-three-b', 474, 524, 330, 72, '<b>Family</b><br><span style="color:#66756E">What posterior structure is impossible?</span>', { fontSize: 17, fontFamily: SERIF, lineHeight: 1.5, align: 'center' }),
    text('summary-three-c', 852, 524, 330, 72, '<b>Prediction</b><br><span style="color:#66756E">Does the model explain held-out data?</span>', { fontSize: 17, fontFamily: SERIF, lineHeight: 1.5, align: 'center' }),
    ...chrome('Synthesis', C.green)
  );
  return {
    id: 'summary',
    background: C.paper,
    transition: 'none',
    notes: 'Close with the four explicit choices: target, family, objective, optimizer. The final three checks separate numerical convergence, expressive adequacy, and predictive usefulness.',
    elements
  };
}

function referencesSlide() {
  const refs = [
    ['[1]', 'Jordan et al. (1999)', 'An Introduction to Variational Methods for Graphical Models.', 'https://doi.org/10.1023/A:1007665907178'],
    ['[2]', 'Bishop (2006)', 'Pattern Recognition and Machine Learning · Chapters 9–10.', 'https://link.springer.com/book/9780387310732'],
    ['[3]', 'Dempster, Laird & Rubin (1977)', 'Maximum Likelihood from Incomplete Data via the EM Algorithm.', 'https://doi.org/10.1111/j.2517-6161.1977.tb01600.x'],
    ['[4]', 'Neal & Hinton (1998)', 'A View of the EM Algorithm that Justifies Incremental, Sparse, and Other Variants.', 'https://doi.org/10.1007/978-94-011-5014-9_12'],
    ['[5]', 'Hoffman et al. (2013)', 'Stochastic Variational Inference.', 'https://jmlr.org/papers/v14/hoffman13a.html'],
    ['[6]', 'Kingma & Welling (2014)', 'Auto-Encoding Variational Bayes.', 'https://arxiv.org/abs/1312.6114'],
    ['[7]', 'Blei, Kucukelbir & McAuliffe (2017)', 'Variational Inference: A Review for Statisticians.', 'https://doi.org/10.1080/01621459.2017.1285773'],
    ['[8]', 'Yao et al. (2018)', 'Yes, but Did It Work? Evaluating Variational Inference.', 'https://proceedings.mlr.press/v80/yao18a.html']
  ];
  const elements = [
    ...heading('Sources', 'Foundations and further reading.', 'Select a reference to open the paper or textbook.', C.green)
  ];
  refs.forEach(([number, author, title, link], index) => {
    const col = index % 2;
    const row = Math.floor(index / 2);
    const x = 72 + col * 576;
    const y = 182 + row * 100;
    elements.push(card(`ref-card-${index}`, x, y, 552, 84, index % 4 < 2 ? C.panel : C.soft, C.rule, 10));
    elements.push(text(`ref-number-${index}`, x + 14, y + 14, 44, 18, number, { fontSize: 9.5, fontFamily: MONO, fontWeight: 900, color: C.rust, link }));
    elements.push(text(`ref-author-${index}`, x + 62, y + 11, 465, 22, author, { fontSize: 17, fontFamily: SERIF, fontWeight: 700, color: C.ink, link }));
    elements.push(text(`ref-title-${index}`, x + 62, y + 38, 465, 34, title, { fontSize: 14, color: C.muted, lineHeight: 1.28, link }));
  });
  elements.push(
    card('ref-note-card', 72, 606, 1136, 54, C.soft, C.green, 10),
    text('ref-note', 92, 615, 1096, 36, '<a href="/variational-inference-em/">Try seven related experiments on the ELBO, KL direction, mixtures and Bayesian inference →</a>', { fontSize: 13, fontFamily: MONO, fontWeight: 800, color: C.green, align: 'center', valign: 'middle' }),
    ...chrome('References', C.green)
  );
  return {
    id: 'references',
    background: C.paper,
    transition: 'none',
    notes: 'Point to the primary EM paper, the variational-methods tutorial, the modern review, and the diagnostics reference. Restate that the live mixture is a deterministic teaching model.',
    elements
  };
}

const slides = [
  overviewSlide(),
  problemSlide(),
  elboSlide(),
  elboEquationsSlide(),
  meanFieldSlide(),
  caviSlide(),
  klDirectionSlide(),
  emIntroSlide(),
  emLiveSlide(),
  emEquationsSlide(),
  stochasticSlide(),
  diagnosticsSlide(),
  connectionsSlide(),
  summarySlide(),
  referencesSlide()
];

for (const [index, slide] of slides.entries()) {
  slide.elements.push(text('slide-number', 940, 684, 82, 20, `${String(index+1).padStart(2,'0')} / ${slides.length}`, {
    fontFamily: MONO, fontSize: 10, color: C.muted, align: 'center'
  }));
}
slides[0].elements.push(text('cover-count', 82, 592, 690, 25, `${slides.length} SLIDES · 1 LIVE LAB · 48 SYNTHETIC OBSERVATIONS`, {
  fontSize: 12, fontFamily: MONO, color: C.green
}));

export const deck = {
  format: 'bento/slides',
  version: 1,
  docId: 'variational-inference-bento',
  title: 'Variational Inference: Approximation by Optimization',
  readonly: true,
  meta: {
    author: 'Bai Liping',
    subject: 'Variational inference, ELBOs, EM, and stochastic optimization',
    company: 'bailiping.com'
  },
  size: { width: WIDTH, height: HEIGHT },
  theme: { background: C.paper, color: C.ink, accent: C.green, fontFamily: SANS },
  slides
};

function indexOf(id) {
  const index = slides.findIndex(slide => slide.id === id);
  if (index < 0) throw new Error(`Unknown slide ${id}`);
  return index;
}

export const inlineLiveMap = [
  {
    introSlide: 'em',
    slide: 'em-live',
    slideIndex: indexOf('em-live'),
    inline: true,
    layout: 'region',
    bounds: LIVE_BOUNDS,
    src: './live/?demo=em&embed=region',
    source: './live/?demo=em',
    title: 'Interactive expectation-maximization experiment',
    sandbox: 'allow-scripts',
    hideSource: true,
    readyMessage: true,
    unloadWhenHidden: true
  }
];
