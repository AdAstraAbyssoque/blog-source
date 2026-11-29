/* One decorative scene. Nothing here controls navigation or scroll position. */
(() => {
  if (window.raincedarScene) return;
  window.raincedarScene = true;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  let scene, stop, frame = 0, listening = false;
  const measure = () => Math.max(220, Math.min(420, window.innerHeight * .58));
  const paint = () => {
    frame = 0;
    if (!scene || !scene.isConnected || reduced.matches) return;
    const p = Math.min(1, Math.max(0, window.scrollY / stop));
    scene.style.setProperty('--rc-scene', p.toFixed(3));
  };
  const tick = () => {
    if (scene && !frame && !reduced.matches) frame = requestAnimationFrame(paint);
  };
  const resize = () => { stop = measure(); tick(); };
  const reset = () => {
    const next = document.querySelector('.rc-landing');
    if (next !== scene && scene) scene.style.removeProperty('--rc-scene');
    scene = next;
    if (scene && !reduced.matches && !listening) {
      window.addEventListener('scroll', tick, { passive: true });
      window.addEventListener('resize', resize, { passive: true });
      listening = true;
    } else if ((!scene || reduced.matches) && listening) {
      window.removeEventListener('scroll', tick);
      window.removeEventListener('resize', resize);
      listening = false;
    }
    if (reduced.matches && scene) scene.style.removeProperty('--rc-scene');
    resize();
  };
  reduced.addEventListener('change', reset);
  window.addEventListener('pageshow', reset);
  document.addEventListener('pjax:complete', reset);
  reset();
})();
