// Theme toggle: remembers the choice; the default follows the system setting.
document.getElementById('theme').addEventListener('click', () => {
  const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = t;
  localStorage.setItem('theme', t);
});
// One shared audio element for all sample buttons: playing one sample stops the previous one.
(() => {
  const audio = new Audio();
  audio.preload = 'none';
  let cur = null;
  const fmt = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
  const reset = el => { el.classList.remove('on'); el.querySelector('i').style.width = '0';
    el.querySelector('time').textContent = el.dataset.dur; };
  document.querySelectorAll('.pl').forEach(el => {
    el.dataset.dur = el.querySelector('time').textContent;
    el.querySelector('button').addEventListener('click', () => {
      if (cur === el) { audio.paused ? audio.play() : audio.pause(); return; }
      if (cur) reset(cur);
      cur = el; audio.src = el.dataset.src; audio.play();
    });
    el.querySelector('.bar').addEventListener('click', ev => {
      if (cur !== el || !audio.duration) return;
      const r = ev.currentTarget.getBoundingClientRect();
      audio.currentTime = (ev.clientX - r.left) / r.width * audio.duration;
    });
  });
  audio.addEventListener('play', () => cur && cur.classList.add('on'));
  audio.addEventListener('pause', () => cur && cur.classList.remove('on'));
  audio.addEventListener('timeupdate', () => {
    if (!cur || !audio.duration) return;
    cur.querySelector('i').style.width = (100 * audio.currentTime / audio.duration) + '%';
    cur.querySelector('time').textContent = fmt(audio.currentTime);
  });
  audio.addEventListener('ended', () => { if (cur) reset(cur); cur = null; });
})();
