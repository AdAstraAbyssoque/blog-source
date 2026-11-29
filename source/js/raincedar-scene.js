/* One decorative scene. Nothing here controls navigation or scroll position. */
(() => {
  if (window.raincedarScene) return;
  window.raincedarScene = true;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const narrow = window.matchMedia('(max-width: 768px)');
  let scene, stop, frame = 0, listening = false;
  const measure = () => narrow.matches ? 142 : Math.max(220, Math.min(420, window.innerHeight * .58));
  const paint = () => {
    frame = 0;
    if (!scene || !scene.isConnected || reduced.matches) return;
    const p = Math.min(1, Math.max(0, window.scrollY / stop));
    scene.style.setProperty('--rc-scene', p.toFixed(3));
    if (narrow.matches) {
      scene.style.setProperty('--rc-branch-x', (-24 * p).toFixed(1) + 'px');
      scene.style.setProperty('--rc-branch-y', (-80 * p).toFixed(1) + 'px');
      scene.style.setProperty('--rc-sun-x', (16 * p).toFixed(1) + 'px');
      scene.style.setProperty('--rc-sun-y', (51 * p).toFixed(1) + 'px');
    }
  };
  const tick = () => {
    if (scene && !frame && !reduced.matches) frame = requestAnimationFrame(paint);
  };
  const resize = () => { stop = measure(); tick(); };
  const clear = (element) => {
    for (const key of ['scene','branch-x','branch-y','sun-x','sun-y'])
      element.style.removeProperty('--rc-' + key);
  };
  const reset = () => {
    const next = document.querySelector('.rc-landing');
    if (next !== scene && scene) clear(scene);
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
    if (reduced.matches && scene) clear(scene);
    resize();
  };
  if (reduced.addEventListener) reduced.addEventListener('change', reset);
  else if (reduced.addListener) reduced.addListener(reset);
  window.addEventListener('pageshow', reset);
  document.addEventListener('pjax:complete', reset);
  reset();
})();
