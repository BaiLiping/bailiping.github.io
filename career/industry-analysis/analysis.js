(() => {
  'use strict';

  const form = document.getElementById('report-filters');
  const search = document.getElementById('report-search');
  const scope = document.getElementById('report-scope');
  const source = document.getElementById('report-source');
  const robotics = document.getElementById('report-robotics');
  const localization = document.getElementById('report-localization');
  const count = document.getElementById('report-result-count');
  const empty = document.getElementById('report-empty');
  const cards = Array.from(document.querySelectorAll('.report-card')).map(card => ({
    element: card,
    scope: card.dataset.scope,
    source: card.dataset.source,
    robotics: card.dataset.robotics === 'true',
    localization: card.dataset.localization === 'true',
    category: card.dataset.category,
    text: `${card.textContent} ${card.dataset.tags || ''}`.toLocaleLowerCase('en'),
  }));

  if (form && search && scope && source && robotics && localization && count && empty) {
    const filter = () => {
      const terms = search.value.trim().toLocaleLowerCase('en').split(/\s+/).filter(Boolean);
      let shown = 0;
      let contextShown = 0;
      let researchShown = 0;
      for (const card of cards) {
        const matches = (scope.value === 'all' || card.scope === scope.value)
          && (source.value === 'all' || card.source === source.value)
          && (!robotics.checked || card.robotics)
          && (!localization.checked || card.localization)
          && terms.every(term => card.text.includes(term));
        card.element.hidden = !matches;
        shown += Number(matches);
        contextShown += Number(matches && card.category === 'context');
        researchShown += Number(matches && card.category === 'research');
      }
      count.textContent = `Showing ${shown} of ${cards.length} sources · ${shown - contextShown - researchShown} analyst · ${researchShown} research · ${contextShown} context`;
      empty.hidden = shown !== 0;
    };
    form.hidden = false;
    count.hidden = false;
    form.addEventListener('submit', event => event.preventDefault());
    search.addEventListener('input', filter);
    scope.addEventListener('change', filter);
    source.addEventListener('change', filter);
    robotics.addEventListener('change', filter);
    localization.addEventListener('change', filter);
    form.addEventListener('reset', () => {
      search.value = '';
      scope.value = 'all';
      source.value = 'all';
      robotics.checked = false;
      localization.checked = false;
      filter();
    });
    const revealLinkedReport = () => {
      const selected = cards.find(card => `#${card.element.id}` === window.location.hash);
      if (selected && selected.element.hidden) {
        form.reset();
        selected.element.scrollIntoView({ block: 'start' });
      }
    };
    window.addEventListener('hashchange', revealLinkedReport);
    filter();
    revealLinkedReport();
  }

  const review = document.getElementById('review-date');
  const notice = document.getElementById('review-stale-notice');
  if (review && notice) {
    const today = new Intl.DateTimeFormat('sv-SE', {
      timeZone: 'Europe/Stockholm', year: 'numeric', month: '2-digit', day: '2-digit',
    }).format(new Date());
    const ageDays = (Date.parse(`${today}T00:00:00Z`) - Date.parse(`${review.dateTime}T00:00:00Z`)) / 86400000;
    notice.hidden = !Number.isFinite(ageDays) || ageDays <= 9;
  }
})();
