import { h } from './dom.js';
import { icon } from './icons.js';
import { ApiClient } from './api.js';
import { loadState, saveState } from './state.js';
import { isChatModel, modelTitle, errorMessage } from './format.js';
import { toast, themeIcon } from './components/ui.js';
import { initDownloads, subscribeDownloads } from './downloads.js';
import { createDownloadPopover } from './components/download-popover.js';
import { mountPlayground } from './views/playground.js';
import { mountModels } from './views/models.js';
import { mountBackends } from './views/backends.js';
import { mountGateway } from './views/gateway.js';
import { mountSettings } from './views/settings.js';

const views = {
  chat: { title: '对话', subtitle: '网关 Playground', mount: mountPlayground },
  models: { title: '模型', subtitle: '管理本地模型与设备', mount: mountModels },
  backends: { title: '后端', subtitle: '下载和管理推理后端', mount: mountBackends },
  gateway: { title: '网关', subtitle: '模型名与上游路由', mount: mountGateway },
  settings: { title: '设置', subtitle: '外观、对话与运行时', mount: mountSettings },
};

const navItems = [
  ['chat', '对话', 'chat'],
  ['models', '模型', 'models'],
  ['backends', '后端', 'box'],
  ['gateway', '网关', 'cloud'],
  ['settings', '设置', 'settings'],
];

const app = document.getElementById('app');
const state = loadState();
let api = null;
let models = [];
let devices = [];
let graphics = [];
let sidecars = true;
let platform = 'desktop';
let mainEl = null;
let workspaceEl = null;
let downloadPopover = null;
let persistTimer = null;
const viewCache = new Map();

function applyTheme() {
  if (state.theme === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = state.theme;
  window.__TAURI__?.core?.invoke('set_window_theme', { theme: state.theme }).catch(() => {});
}

function persist() {
  if (persistTimer) {
    clearTimeout(persistTimer);
    persistTimer = null;
  }
  saveState(state);
}

function persistSoon() {
  if (persistTimer) return;
  persistTimer = setTimeout(() => {
    persistTimer = null;
    saveState(state);
  }, 250);
}

function modelById(id) {
  return models.find((model) => model.id === id) ?? null;
}

function currentModel() {
  return modelById(state.modelSelection?.chat ?? null);
}

function modelRank(model) {
  const id = model.id.toLowerCase();
  let rank = 0;
  if (model.loaded) rank -= 40;
  if (model.route_error) rank += 100;
  if (id.includes('tiny')) rank += 60;
  else if (id.includes('0.6b')) rank += id.includes('onnx') ? 0 : 3;
  else if (id.includes('256m')) rank += 4;
  else if (id.includes('2b')) rank += 10;
  else if (id.includes('7b')) rank += 20;
  return rank;
}

function sortModels(list) {
  return [...list].sort((a, b) => modelRank(a) - modelRank(b) || a.id.localeCompare(b.id));
}

function chooseChatModel() {
  const candidates = models.filter((model) => isChatModel(model) && !model.route_error);
  if (!candidates.length) return;
  const remembered = state.modelSelection?.chat;
  if (candidates.some((model) => model.id === remembered)) return;
  state.modelSelection.chat = candidates[0].id;
  state.selectedModel = candidates[0].id;
  persist();
}

function routeKey() {
  return state.view;
}

function sidebar() {
  const context = [];
  if (state.view === 'chat') {
    context.push(h('button', {
      class: 'btn primary',
      type: 'button',
      onClick: () => document.dispatchEvent(new CustomEvent('uniinfer:new-chat')),
    }, h('span', { html: icon('plus', 15) }), h('span', { text: '新对话' })));
    const model = currentModel();
    context.push(h('div', { class: 'sidebar-section' },
      h('div', { class: 'sidebar-heading' }, h('span', { text: '当前模型' })),
      h('div', { class: 'runtime-detail', style: 'padding:0 9px', text: model ? modelTitle(model) : '自动选择' }),
    ));
  } else if (state.view === 'backends') {
    const nav = h('div', { class: 'sidebar-section' });
    nav.append(h('div', { class: 'sidebar-heading' }, h('span', { text: '后端' })));
    const items = [
      ['总览', 'box', () => document.querySelector('.main')?.scrollTo({ top: 0, behavior: 'smooth' })],
      ['已安装', 'cpu', () => document.getElementById('backend-installed')?.scrollIntoView({ behavior: 'smooth', block: 'start' })],
      ['可下载', 'cloud', () => document.getElementById('backend-available')?.scrollIntoView({ behavior: 'smooth', block: 'start' })],
    ];
    for (const [label, iconName, action] of items) {
      nav.append(h('button', { class: 'nav-item', type: 'button', onClick: action },
        h('span', { html: icon(iconName, 16) }), h('span', { text: label })));
    }
    context.push(nav);
  } else if (state.view === 'models') {
    const links = [
      ['online', '在线模型', 'cloud'],
      ['installed', '已安装', 'models'],
      ['import', '导入', 'folder'],
      ['devices', '设备', 'cpu'],
    ];
    const nav = h('div', { class: 'sidebar-section' });
    nav.append(h('div', { class: 'sidebar-heading' }, h('span', { text: '模型分类' })));
    for (const [id, label, iconName] of links) {
      nav.append(h('button', {
        class: `nav-item ${state.subview === id ? 'active' : ''}`, type: 'button',
        onClick: () => setSubview(id),
      }, h('span', { html: icon(iconName, 16) }), h('span', { text: label })));
    }
    context.push(nav);
  } else if (state.view === 'gateway') {
    const nav = h('div', { class: 'sidebar-section' });
    nav.append(h('div', { class: 'sidebar-heading' }, h('span', { text: '路由' })));
    const items = [
      ['路由表', 'cloud', () => document.getElementById('gateway-routes')?.scrollIntoView({ behavior: 'smooth', block: 'start' })],
      ['匹配与密钥', 'settings', () => document.getElementById('gateway-help')?.scrollIntoView({ behavior: 'smooth', block: 'start' })],
    ];
    for (const [label, iconName, action] of items) {
      nav.append(h('button', { class: 'nav-item', type: 'button', onClick: action },
        h('span', { html: icon(iconName, 16) }), h('span', { text: label })));
    }
    context.push(nav);
  }
  const loaded = models.filter((model) => model.loaded).length;
  const deviceClasses = [...new Set(devices.map((device) => device.class))];
  context.push(h('div', { class: 'sidebar-footer' },
    h('div', { class: 'runtime-card' },
      h('div', { class: 'runtime-row' }, h('span', { class: 'status-dot' }), h('strong', { text: '推理网关' })),
      h('div', { class: 'runtime-row runtime-detail' }, h('span', { text: `${loaded} 已加载 · ${models.length} 已配置` })),
      h('div', { class: 'runtime-row runtime-detail' }, h('span', { html: icon('cpu', 12) }), h('span', { text: deviceClasses.join(' / ') || '未检测设备' })),
    ),
  ));
  return h('aside', { class: 'sidebar' }, ...context);
}

function titlebar() {
  const tabs = h('nav', { class: 'top-tabs', attrs: { 'aria-label': '主导航' } });
  for (const [id, label, iconName] of navItems.filter(([id]) => sidecars || id !== 'backends')) {
    tabs.append(h('button', {
      class: `tab ${state.view === id ? 'active' : ''}`,
      type: 'button', onClick: () => navigate(id),
    }, h('span', { html: icon(iconName, 15) }), h('span', { text: label })));
  }
  const actions = h('div', { class: 'titlebar-actions' });
  actions.append(h('button', {
    class: 'btn btn-icon ghost', type: 'button', title: `主题：${themeLabel(state.theme)}`,
    attrs: { 'data-theme-toggle': '' }, onClick: () => cycleTheme(),
    html: icon(themeIcon(state.theme), 16),
  }));
  actions.append(h('div', { class: 'download-slot' }));
  const controls = h('div', { class: 'window-controls' },
    h('button', { class: 'window-btn', type: 'button', title: '最小化', onClick: () => windowCommand('window_minimize'), html: icon('minus', 14) }),
    h('button', { class: 'window-btn', type: 'button', title: '最大化', onClick: () => windowCommand('window_toggle_maximize'), html: icon('square', 12) }),
    h('button', { class: 'window-btn close', type: 'button', title: '关闭', onClick: () => windowCommand('window_close'), html: icon('x', 14) }),
  );
  return h('header', {
    class: 'titlebar',
    attrs: { 'data-tauri-drag-region': '' },
    onMousedown: (event) => {
      if (event.button !== 0) return;
      if (event.target.closest('button, select, input, a, .window-controls, .download-popover')) return;
      windowCommand('window_start_dragging');
    },
    onDblclick: (event) => {
      if (event.target.closest('button, select, input, a, .window-controls, .download-popover')) return;
      windowCommand('window_toggle_maximize');
    },
  },
    h('div', { class: 'topbar-brand', attrs: { 'data-tauri-drag-region': '' } },
      h('div', { class: 'brand-mark', html: icon('sparkles', 15) }),
      h('div', { class: 'brand-text' }, h('strong', { text: 'UniInfer' }), h('span', { text: '推理网关' })),
    ),
    tabs,
    actions,
    controls,
  );
}

function windowCommand(command) {
  window.__TAURI__?.core?.invoke(command).catch?.(() => {});
}

function themeLabel(theme) {
  return theme === 'light' ? '浅色' : theme === 'dark' ? '深色' : '跟随系统';
}

function ensureWorkspace() {
  if (!mainEl) {
    mainEl = h('main', { class: 'main', id: 'view' });
    workspaceEl = h('div', { class: 'workspace' }, mainEl);
  }
  return workspaceEl;
}

function renderShell() {
  app.dataset.view = state.view;
  app.replaceChildren(titlebar(), sidebar(), ensureWorkspace());
  if (downloadPopover) app.querySelector('.download-slot')?.append(downloadPopover.element);
}

function renderView() {
  chooseChatModel();
  const key = routeKey();
  const meta = views[state.view];
  let entry = viewCache.get(key);
  if (!entry) {
    const host = h('div', { class: 'view', attrs: { 'data-route': key } });
    mainEl.append(host);
    entry = { host, cleanup: null };
    viewCache.set(key, entry);
    entry.cleanup = meta.mount(host, createContext()) ?? null;
  }
  for (const [cachedKey, cached] of viewCache) {
    cached.host.hidden = cachedKey !== key;
  }
  document.dispatchEvent(new CustomEvent('uniinfer:show', { detail: { key } }));
  document.dispatchEvent(new CustomEvent('uniinfer:model'));
}

function invalidateView(key) {
  const entry = viewCache.get(key);
  if (!entry) return;
  try { entry.cleanup?.(); } catch { /* a broken view must not block navigation */ }
  entry.host.remove();
  viewCache.delete(key);
}

function createContext() {
  return {
    state,
    api,
    models: () => models,
    devices: () => devices,
    graphics: () => graphics,
    currentModel,
    setModel,
    navigate,
    subview: () => state.subview,
    setSubview,
    refreshModels,
    reload: () => { invalidateView(routeKey()); renderShell(); renderView(); },
    persist,
    persistSoon,
    setTheme,
    restart: () => window.__TAURI__?.core?.invoke('restart_app'),
    mobile: () => platform === 'mobile',
  };
}

function setModel(id) {
  state.modelSelection.chat = id || null;
  state.selectedModel = id || null;
  persist();
  document.dispatchEvent(new CustomEvent('uniinfer:model'));
}

function setTheme(theme) {
  state.theme = theme;
  persist();
  applyTheme();
  const button = app.querySelector('[data-theme-toggle]');
  if (button) {
    button.innerHTML = icon(themeIcon(state.theme), 17);
    button.title = `主题：${themeLabel(state.theme)}`;
  }
  document.dispatchEvent(new CustomEvent('uniinfer:theme', { detail: { theme } }));
}

function cycleTheme() {
  const next = state.theme === 'system' ? 'light' : state.theme === 'light' ? 'dark' : 'system';
  setTheme(next);
}

function navigate(view) {
  if (!views[view]) return;
  state.view = view;
  if (view === 'models' && !['online', 'installed', 'devices', 'import'].includes(state.subview)) {
    state.subview = 'online';
  }
  persist();
  renderShell();
  renderView();
}

function setSubview(subview) {
  state.subview = subview;
  persist();
  invalidateView('models');
  renderShell();
  renderView();
}

function watchDownloads() {
  const previous = new Map();
  subscribeDownloads((tasks) => {
    for (const task of tasks) {
      const before = previous.get(task.id);
      previous.set(task.id, task.status);
      if (before && before !== 'done' && task.status === 'done') {
        if (task.kind === 'backend') {
          const variant = task.variant_label ? ` ${task.variant_label}` : '';
          toast(`${task.repo}${variant} 引擎已安装`, 'success');
          void api.backends().catch(() => {});
        } else {
          toast(`${task.repo} 下载完成并已加入模型库`, 'success');
          void refreshModels({ silent: true }).catch(() => {});
        }
      }
    }
  });
}

async function refreshModels({ silent = false } = {}) {
  try {
    await api.refreshModels();
    const [modelBody, deviceBody] = await Promise.all([api.models(), api.devices()]);
    models = sortModels((modelBody.data ?? []).filter((model) => !model.id.startsWith('tiny-')));
    devices = deviceBody.devices ?? [];
    graphics = deviceBody.graphics ?? [];
    chooseChatModel();
    document.dispatchEvent(new CustomEvent('uniinfer:model'));
    document.dispatchEvent(new CustomEvent('uniinfer:models'));
    if (silent) {
      const existing = app.querySelector('.sidebar');
      if (existing) existing.replaceWith(sidebar());
    } else {
      renderShell();
      renderView();
    }
    return models;
  } catch (error) {
    toast(`刷新模型失败：${errorMessage(error)}`, 'error');
    throw error;
  }
}

function fatal(status) {
  app.replaceChildren(h('div', { class: 'fatal' },
    h('div', { class: 'empty-icon', html: icon('alert', 26) }),
    h('h1', { text: '本地运行时没有启动' }),
    h('p', { class: 'muted', text: 'UniInfer 无法加载已配置的模型。检查模型清单或重启应用。' }),
    h('div', { class: 'code', text: `${status.error ?? '未知错误'}\n\n清单：${status.manifest ?? '未配置'}` }),
    h('div', { class: 'row' },
      h('button', { class: 'btn primary', type: 'button', text: '重试', onClick: () => location.reload() }),
      status.platform === 'mobile'
        ? null
        : h('button', { class: 'btn', type: 'button', text: '重启应用', onClick: () => window.__TAURI__?.core?.invoke('restart_app') }),
    ),
  ));
}

async function boot() {
  applyTheme();
  if (!views[state.view]) state.view = 'chat';
  let status;
  try {
    status = await window.__TAURI__.core.invoke('api_info');
  } catch (error) {
    fatal({ error: errorMessage(error), manifest: 'Tauri bridge unavailable' });
    return;
  }
  if (!status.info) {
    fatal(status);
    return;
  }
  sidecars = status.sidecars !== false;
  platform = status.platform ?? 'desktop';
  if (!sidecars && state.view === 'backends') state.view = 'chat';
  api = new ApiClient(status.info);
  downloadPopover = createDownloadPopover();
  await initDownloads();
  watchDownloads();
  try {
    const [modelBody, deviceBody] = await Promise.all([api.models(), api.devices()]);
    models = sortModels((modelBody.data ?? []).filter((model) => !model.id.startsWith('tiny-')));
    devices = deviceBody.devices ?? [];
    graphics = deviceBody.graphics ?? [];
    chooseChatModel();
    renderShell();
    renderView();
  } catch (error) {
    fatal({ error: errorMessage(error), manifest: status.manifest });
  }
}

document.addEventListener('keydown', (event) => {
  const mod = event.ctrlKey || event.metaKey;
  if (!mod) return;
  if (event.key.toLowerCase() === 'k') {
    event.preventDefault();
    state.view = 'chat';
    persist();
    renderShell();
    renderView();
    document.dispatchEvent(new CustomEvent('uniinfer:new-chat'));
  }
  if (event.key === ',') {
    event.preventDefault();
    navigate('settings');
  }
});

void boot();
