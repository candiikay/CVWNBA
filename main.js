/* The Machine Tries to See Caitlin Clark — main.js
   Scroll fades, autoplay-on-visible, TOC active-state, print-poster bridge.
*/

(() => {
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ------------------------------------------------------------------ *
   * Fade-in on scroll
   * ------------------------------------------------------------------ */
  const FADE_SELECTORS = [
    '.section .section__head',
    '.section .col',
    '.section .exp',
    '.section .exp-strip',
    '.section .process-grid',
    '.section .learned',
    '.colophon__inner',
  ];

  const fadeTargets = document.querySelectorAll(FADE_SELECTORS.join(','));

  if (reducedMotion || !('IntersectionObserver' in window)) {
    fadeTargets.forEach(el => el.classList.add('is-visible'));
  } else {
    fadeTargets.forEach(el => el.classList.add('fade-in'));
    const io = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-visible');
          io.unobserve(entry.target);
        }
      });
    }, { threshold: 0.05, rootMargin: '0px 0px 20% 0px' });
    fadeTargets.forEach(el => io.observe(el));

    // Safety net for headless/screenshot/print contexts
    setTimeout(() => {
      fadeTargets.forEach(el => el.classList.add('is-visible'));
    }, 2500);
  }

  /* ------------------------------------------------------------------ *
   * Autoplay experiment videos on visible
   * ------------------------------------------------------------------ */
  const videos = document.querySelectorAll('video[data-autoplay]');
  if (videos.length && 'IntersectionObserver' in window) {
    const vio = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        const v = entry.target;
        if (entry.isIntersecting) {
          v.play().catch(() => {});
        } else {
          v.pause();
        }
      });
    }, { threshold: 0.35 });
    videos.forEach(v => vio.observe(v));
  }

  /* ------------------------------------------------------------------ *
   * TOC active-state — highlight section currently in view
   * ------------------------------------------------------------------ */
  const tocLinks = document.querySelectorAll('.toc a[href^="#"]');
  if (tocLinks.length && 'IntersectionObserver' in window) {
    const linkById = new Map();
    tocLinks.forEach(a => linkById.set(a.getAttribute('href').slice(1), a));

    const sections = Array.from(linkById.keys())
      .map(id => document.getElementById(id))
      .filter(Boolean);

    const tio = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        const link = linkById.get(entry.target.id);
        if (!link) return;
        if (entry.isIntersecting) {
          tocLinks.forEach(a => a.classList.remove('is-active'));
          link.classList.add('is-active');
        }
      });
    }, { rootMargin: '-40% 0px -55% 0px', threshold: 0 });

    sections.forEach(s => tio.observe(s));
  }

  /* ------------------------------------------------------------------ *
   * Smooth in-page anchors
   * ------------------------------------------------------------------ */
  document.querySelectorAll('a[href^="#"]').forEach(a => {
    a.addEventListener('click', (e) => {
      const id = a.getAttribute('href').slice(1);
      const target = document.getElementById(id);
      if (target) {
        e.preventDefault();
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        history.replaceState(null, '', '#' + id);
      }
    });
  });
})();
