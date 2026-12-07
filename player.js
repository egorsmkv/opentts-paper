// Figure slider with thumbnails, arrows, keys and swipe; lightbox with click-to-zoom.
(() => {
  const slider = document.querySelector('.slider');
  if (!slider) return;
  const slides = [...slider.querySelectorAll('.slide')], thumbs = [...document.querySelectorAll('.thumb')];
  let i = 0;
  const go = k => {
    i = (k + slides.length) % slides.length;
    slides.forEach((s, n) => s.classList.toggle('cur', n === i));
    thumbs.forEach((t, n) => t.classList.toggle('cur', n === i));
  };
  slider.querySelector('.prev').onclick = () => go(i - 1);
  slider.querySelector('.next').onclick = () => go(i + 1);
  thumbs.forEach((t, n) => t.onclick = () => go(n));
  slider.addEventListener('keydown', ev => {
    const f = document.dir === 'rtl' ? -1 : 1;  // visual direction: in RTL the next figure is to the left
    if (ev.key === 'ArrowLeft') go(i - f); else if (ev.key === 'ArrowRight') go(i + f);
  });
  let x0 = null;
  slider.addEventListener('touchstart', ev => { x0 = ev.touches[0].clientX; }, {passive: true});
  slider.addEventListener('touchend', ev => {
    if (x0 === null) return;
    const dx = ev.changedTouches[0].clientX - x0; x0 = null;
    const f = document.dir === 'rtl' ? -1 : 1;
    if (Math.abs(dx) > 40) go(dx < 0 ? i + f : i - f);
  });
  const lb = document.getElementById('lightbox'), view = lb.querySelector('.lb-view'), img = view.querySelector('img');
  const open = n => {
    const src = slides[n].querySelector('img');
    img.src = src.src; img.alt = src.alt;
    lb.querySelector('.lb-cap').textContent = slides[n].querySelector('figcaption').textContent;
    view.classList.remove('big'); lb.showModal();
  };
  slides.forEach((s, n) => s.querySelector('.zoomer').onclick = () => open(n));
  img.onclick = ev => {
    const big = view.classList.toggle('big');
    if (big) {  // keep the clicked point under the cursor
      const r = img.getBoundingClientRect(), fx = (ev.clientX - r.left) / r.width, fy = (ev.clientY - r.top) / r.height;
      requestAnimationFrame(() => {
        view.scrollLeft = fx * img.offsetWidth - view.clientWidth / 2;
        view.scrollTop = fy * img.offsetHeight - view.clientHeight / 2;
      });
    }
  };
  lb.querySelector('.lb-close').onclick = () => lb.close();
  lb.addEventListener('keydown', ev => {
    if (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight') {
      const f = document.dir === 'rtl' ? -1 : 1;
      go(i + (ev.key === 'ArrowRight' ? f : -f)); open(i);
    }
  });
  view.addEventListener('click', ev => { if (ev.target === view) lb.close(); });
})();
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

// Compact video: click to play/pause, progress bar, fullscreen; pauses audio samples and vice versa.
(() => {
  document.querySelectorAll('.vbox').forEach(box => {
    const v = box.querySelector('video'), bar = box.querySelector('.vbar i');
    const dur = box.closest('figure').querySelector('.vdur');
    const fmt = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
    const toggle = () => {
      if (v.paused) { document.querySelectorAll('audio').forEach(a => a.pause()); v.play(); } else v.pause();
    };
    box.addEventListener('click', ev => { if (!ev.target.closest('.vfull')) toggle(); });
    v.addEventListener('play', () => box.classList.add('on'));
    v.addEventListener('pause', () => box.classList.remove('on'));
    v.addEventListener('ended', () => { box.classList.remove('on'); bar.style.width = '0'; });
    v.addEventListener('timeupdate', () => {
      if (v.duration) { bar.style.width = (100 * v.currentTime / v.duration) + '%'; dur.textContent = fmt(v.currentTime) + ' / ' + fmt(v.duration); }
    });
    document.addEventListener('play', ev => { if (ev.target !== v) v.pause(); }, true);
    box.querySelector('.vfull').addEventListener('click', () => {
      (v.requestFullscreen || v.webkitEnterFullscreen || (() => {})).call(v);
      if (v.paused) toggle();
    });
  });
})();
