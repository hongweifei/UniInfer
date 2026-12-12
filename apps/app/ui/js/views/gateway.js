import { h } from '../dom.js';
import { icon } from '../icons.js';
import { setBusy, toast } from '../components/ui.js';
import { errorMessage } from '../format.js';

const TARGETS = [['upstream', '上游'], ['local', '本地']];
const KEY_SOURCES = [
  ['environment', '环境变量'],
  ['literal', '字面量'],
  ['none', '无'],
];

function blankRow() {
  return {
    model: '',
    target: 'upstream',
    base_url: '',
    key_source: 'environment',
    key_env: '',
    key: '',
  };
}

function fromRoute(route) {
  const keySource = route.key_source === 'literal'
    ? 'literal'
    : route.key_source === 'environment' ? 'environment' : 'none';
  return {
    model: route.model ?? '',
    target: route.target === 'upstream' ? 'upstream' : 'local',
    base_url: route.base_url ?? '',
    key_source: keySource,
    key_env: route.api_key_env ?? '',
    key: '',
  };
}

function toRoute(row) {
  const route = { model: row.model.trim() };
  if (row.target === 'upstream') {
    const upstream = { base_url: row.base_url.trim() };
    if (row.key_source === 'environment' && row.key_env.trim()) {
      upstream.api_key_env = row.key_env.trim();
    }
    if (row.key_source === 'literal' && row.key.trim()) {
      upstream.api_key = row.key.trim();
    }
    route.upstream = upstream;
  }
  return route;
}

export function mountGateway(root, ctx) {
  const state = { rows: [], loading: true, saving: false, error: null };
  let saveButton = null;

  async function load() {
    state.loading = true;
    state.error = null;
    render();
    try {
      const body = await ctx.api.gatewayRoutes();
      state.rows = (body.routes ?? []).map(fromRoute);
    } catch (failure) {
      state.error = errorMessage(failure);
    }
    state.loading = false;
    render();
  }

  function render() {
    root.replaceChildren(page());
  }

  function page() {
    return h('div', { class: 'page' },
      h('div', { class: 'page-head' },
        h('h2', { text: '网关路由' }),
        h('p', { text: '按请求的 model 字段选择本地模型或 OpenAI 兼容上游。精确名称优先，其次是最长前缀，最后是 * 兜底。' }),
      ),
      state.error ? h('div', { class: 'notice error', text: state.error }) : null,
      state.loading ? h('div', { class: 'notice faint', text: '读取路由中…' }) : routeCard(),
      helpCard(),
    );
  }

  function routeCard() {
    const body = h('div', { class: 'gateway-table' });
    if (state.rows.length) {
      body.append(h('div', { class: 'gateway-row gateway-head' },
        h('span', { text: '模型名称' }),
        h('span', { text: '目标' }),
        h('span', { text: '上游地址' }),
        h('span', { text: '密钥来源' }),
        h('span', { text: '环境变量 / 密钥' }),
        h('span'),
      ));
    }
    state.rows.forEach((row, index) => body.append(routeRow(row, index)));
    if (!state.rows.length) {
      body.append(h('div', { class: 'notice faint', text: '还没有路由。未匹配任何路由的模型继续走本地模型选择。' }));
    }

    saveButton = h('button', {
      class: 'btn primary',
      type: 'button',
      disabled: state.saving,
      onClick: () => void save(),
    }, h('span', { html: icon('check', 14) }), h('span', { text: '保存路由' }));

    return h('div', { class: 'card', attrs: { id: 'gateway-routes' } },
      h('div', { class: 'section-title' },
        h('h2', { text: '路由表' }),
        h('span', { class: 'spacer' }),
        h('span', { class: 'chip', text: `${state.rows.length} 条` }),
      ),
      body,
      h('div', { class: 'row', style: 'margin-top:12px' },
        h('button', {
          class: 'btn',
          type: 'button',
          onClick: () => { state.rows.push(blankRow()); render(); },
        }, h('span', { html: icon('plus', 14) }), h('span', { text: '添加路由' })),
        h('span', { class: 'spacer' }),
        saveButton,
      ),
    );
  }

  function routeRow(row, index) {
    const model = h('input', {
      class: 'input',
      value: row.model,
      placeholder: 'gpt-*',
      onInput: (event) => { row.model = event.target.value; },
    });
    const target = h('select', { class: 'select' },
      ...TARGETS.map(([value, label]) => h('option', { value, text: label })),
    );
    target.value = row.target;
    target.addEventListener('change', () => {
      row.target = target.value;
      render();
    });
    const base = h('input', {
      class: 'input',
      value: row.base_url,
      placeholder: 'https://api.openai.com/v1',
      disabled: row.target !== 'upstream',
      onInput: (event) => { row.base_url = event.target.value; },
    });
    const keySource = h('select', { class: 'select' },
      ...KEY_SOURCES.map(([value, label]) => h('option', { value, text: label })),
    );
    keySource.value = row.key_source;
    keySource.addEventListener('change', () => {
      row.key_source = keySource.value;
      render();
    });
    const key = h('input', {
      class: 'input',
      value: row.key_source === 'environment' ? row.key_env : row.key,
      placeholder: row.key_source === 'environment' ? 'OPENAI_API_KEY' : 'sk-…（留空沿用已保存的密钥）',
      disabled: row.target !== 'upstream' || row.key_source === 'none',
      onInput: (event) => {
        if (row.key_source === 'environment') row.key_env = event.target.value;
        else row.key = event.target.value;
      },
    });
    const remove = h('button', {
      class: 'btn btn-icon ghost',
      type: 'button',
      title: '删除',
      html: icon('trash', 14),
      onClick: () => {
        state.rows.splice(index, 1);
        render();
      },
    });
    return h('div', { class: 'gateway-row' }, model, target, base, keySource, key, remove);
  }

  function helpCard() {
    return h('div', { class: 'card', attrs: { id: 'gateway-help' } },
      h('div', { class: 'section-title' }, h('h2', { text: '匹配与密钥' })),
      h('div', { class: 'notice faint' },
        h('div', { text: '· 模型名称写 gpt-4o 表示精确匹配，写 gpt-* 表示前缀，写 * 表示兜底；只能有一条 *。' }),
        h('div', { text: '· 目标选「本地」时请求进入本地模型选择，适合给某个别名固定一个本地模型。' }),
        h('div', { text: '· 上游地址是包含 /v1 的 API 前缀；密钥优先使用环境变量，字面量密钥适合本机临时调试。' }),
        h('div', { text: '· 字面量密钥留空保存时沿用该路由已保存的密钥；保存后立即生效，无需重启。' }),
      ),
      h('div', { class: 'model-kv' },
        h('strong', { text: '读取' }), h('span', { class: 'mono', text: 'GET /v1/gateway/routes' }),
        h('strong', { text: '保存' }), h('span', { class: 'mono', text: 'PUT /v1/gateway/routes' }),
      ),
    );
  }

  async function save() {
    if (state.saving) return;
    const routes = state.rows
      .filter((row) => row.model.trim())
      .map(toRoute);
    state.saving = true;
    if (saveButton) setBusy(saveButton, true, '保存中…');
    try {
      const result = await ctx.api.saveGatewayRoutes({ routes });
      state.rows = (result.routes ?? []).map(fromRoute);
      state.error = null;
      toast('路由已保存并即时生效', 'success');
      void ctx.refreshModels({ silent: true });
    } catch (failure) {
      state.error = errorMessage(failure);
      toast(state.error, 'error');
    } finally {
      state.saving = false;
      if (saveButton) setBusy(saveButton, false);
      render();
    }
  }

  void load();
  return () => {};
}
