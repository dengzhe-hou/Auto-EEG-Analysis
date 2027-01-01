// Contents: mark the section being read, and open as a panel on narrow screens.
const contents = document.getElementById('contents');
const toggle = document.querySelector('.toc-toggle');
const entries = [...contents.querySelectorAll('ol a')].map(link => ({ link, section: document.querySelector(link.hash) }));
function markSection() {
  const line = window.innerHeight * 0.35;
  let current = entries[0];
  for (const entry of entries) if (entry.section.getBoundingClientRect().top <= line) current = entry;
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) current = entries.at(-1);
  for (const { link } of entries) {
    if (link === current.link) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
let queued = false;
function queueMark() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => { queued = false; markSection(); });
}
window.addEventListener('scroll', queueMark, { passive: true });
window.addEventListener('resize', queueMark);
markSection();
function setContents(open) {
  contents.classList.toggle('open', open);
  toggle.setAttribute('aria-expanded', String(open));
}
toggle.addEventListener('click', () => setContents(toggle.getAttribute('aria-expanded') !== 'true'));
contents.addEventListener('click', event => { if (event.target.closest('a')) setContents(false); });
contents.addEventListener('focusout', event => {
  const next = event.relatedTarget;
  if (next && !contents.contains(next) && !toggle.contains(next)) setContents(false);
});
document.addEventListener('click', event => { if (!contents.contains(event.target) && !toggle.contains(event.target)) setContents(false); });
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && contents.classList.contains('open')) { setContents(false); toggle.focus(); }
});

const tabs = [...document.querySelectorAll('[role="tab"]')];
function selectClient(tab, focus = false) {
  for (const item of tabs) {
    const selected = item === tab;
    item.setAttribute('aria-selected', String(selected));
    item.tabIndex = selected ? 0 : -1;
    document.getElementById(item.getAttribute('aria-controls')).hidden = !selected;
  }
  if (focus) tab.focus();
}
tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectClient(tab));
  tab.addEventListener('keydown', event => {
    let next;
    if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
    if (event.key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length;
    if (event.key === 'Home') next = 0;
    if (event.key === 'End') next = tabs.length - 1;
    if (next !== undefined) {
      event.preventDefault();
      selectClient(tabs[next], true);
    }
  });
});
const copyStatus = document.getElementById('copy-status');
document.querySelectorAll('[data-copy]').forEach(button => {
  const label = button.textContent;
  let timer;
  button.addEventListener('click', async () => {
    const code = document.getElementById(button.dataset.copy);
    let message = copyStatus.dataset.copySuccess;
    try {
      await navigator.clipboard.writeText(code.textContent);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      message = copyStatus.dataset.copyFallback;
    }
    button.textContent = message;
    copyStatus.textContent = message;
    clearTimeout(timer);
    timer = setTimeout(() => { button.textContent = label; copyStatus.textContent = ''; }, 2500);
  });
});

// Search only the resources already rendered in the document; no network requests.
const controls = document.querySelector('.library-controls');
if (controls) {
  controls.hidden = false;
  const resources = [...document.querySelectorAll('.resource-item')];
  const search = document.getElementById('resource-search');
  const group = document.getElementById('resource-group');
  const count = document.getElementById('resource-count');
  const kindButtons = [...document.querySelectorAll('[data-kind][aria-pressed]')];
  let kind = 'recipe';
  function filterResources() {
    const words = search.value.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean);
    let visible = 0;
    for (const item of resources) {
      const text = item.textContent.toLocaleLowerCase();
      const matches = (kind === 'all' || item.dataset.kind === kind)
        && (group.value === 'all' || item.dataset.group === group.value)
        && words.every(word => text.includes(word));
      item.hidden = !matches;
      if (matches) visible++;
    }
    count.textContent = `${visible} ${visible === 1 ? count.dataset.unitOne : count.dataset.unit}`;
    document.getElementById('resource-empty').hidden = visible !== 0;
  }
  kindButtons.forEach(button => button.addEventListener('click', () => {
    kind = button.dataset.kind;
    kindButtons.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
    filterResources();
  }));
  document.querySelectorAll('[data-show-kind]').forEach(link => link.addEventListener('click', () => {
    search.value = '';
    group.value = 'all';
    kindButtons.find(button => button.dataset.kind === link.dataset.showKind).click();
  }));
  search.addEventListener('input', filterResources);
  group.addEventListener('change', filterResources);
  filterResources();
}
