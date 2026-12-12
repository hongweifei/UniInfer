import { h } from '../dom.js';
import { errorMessage, modelTitle } from '../format.js';

const ICONS = {
  send: '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M2 8l12-6-4 12-3-5-5-1z" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></svg>',
  stop: '<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><rect x="3" y="3" width="8" height="8" rx="1" fill="currentColor"/></svg>',
};

export function mountPlayground(root, ctx) {
  const session = {
    history: [],
    draft: null,
    busy: false,
    error: null,
    abort: null,
  };
  const refs = { list: null, input: null, select: null, temperature: null };

  function currentModel() {
    return ctx.currentModel();
  }

  function modelOptions() {
    const models = ctx.models().filter((model) => !model.route_error);
    return models.map((model) => ({
      id: model.id,
      label: model.kind === 'upstream' ? `${model.id} · 上游` : modelTitle(model),
    }));
  }

  function render() {
    root.replaceChildren(view());
    refs.list?.scrollTo({ top: refs.list.scrollHeight });
  }

  function view() {
    const empty = session.history.length === 0 && !session.draft;
    const list = h('div', { class: 'pg-scroll' },
      h('div', { class: 'pg-thread' },
        empty ? welcome() : h('div', { class: 'pg-messages' }, ...visibleMessages().map(messageView)),
        session.error ? h('div', { class: 'pg-notice error', text: session.error }) : null,
      ),
    );
    refs.list = list;
    return h('div', { class: 'pg-view' }, toolbar(), list, composer());
  }

  function toolbar() {
    const select = h('select', { class: 'select pg-model', attrs: { 'aria-label': '模型' } },
      h('option', { value: '', text: '自动选择' }),
      ...modelOptions().map((model) => h('option', { value: model.id, text: model.label })),
    );
    select.value = currentModel()?.id ?? '';
    select.addEventListener('change', () => {
      ctx.setModel(select.value || null);
      render();
    });
    refs.select = select;
    const temperature = h('input', {
      class: 'input',
      type: 'number',
      min: '0',
      max: '2',
      step: '0.1',
      value: String(ctx.state.chatOptions.temperature ?? 0.7),
      onChange: (event) => {
        const value = Number(event.target.value);
        ctx.state.chatOptions.temperature = Number.isFinite(value)
          ? Math.min(2, Math.max(0, value))
          : 0.7;
        event.target.value = String(ctx.state.chatOptions.temperature);
        ctx.persist();
      },
    });
    refs.temperature = temperature;
    return h('div', { class: 'pg-toolbar' },
      h('div', { class: 'pg-toolbar-group' },
        h('span', { class: 'pg-label', text: '模型' }),
        select,
      ),
      h('div', { class: 'pg-toolbar-group' },
        h('span', { class: 'pg-label', text: '温度' }),
        temperature,
      ),
      h('span', { class: 'pg-toolbar-spacer' }),
      h('span', { class: 'pg-toolbar-hint', text: currentModel() ? currentModel().engine ?? '' : '由服务端按能力选择' }),
      h('button', { class: 'btn sm ghost', type: 'button', text: '清空', onClick: clearConversation }),
    );
  }

  function welcome() {
    const models = ctx.models().filter((model) => !model.route_error);
    return h('div', { class: 'pg-welcome' },
      h('h1', { text: 'Playground' }),
      h('p', { text: '同一个接口路由到本地模型或已配置的上游。选择模型后直接对话。' }),
      h('p', { class: 'faint', text: models.length ? `${models.length} 个可用模型` : '还没有可用的模型' }),
    );
  }

  function visibleMessages() {
    return session.draft ? [...session.history, session.draft] : session.history;
  }

  function messageView(message) {
    const isUser = message.role === 'user';
    const parts = [];
    if (message.reasoning) {
      parts.push(h('details', { class: 'pg-reasoning' },
        h('summary', { text: '思考过程' }),
        h('pre', { text: message.reasoning }),
      ));
    }
    parts.push(message.content
      ? h('div', { class: 'pg-text', text: message.content })
      : h('div', { class: 'pg-typing' }));
    return h('article', { class: `pg-msg ${isUser ? 'user' : 'assistant'}` },
      h('div', { class: 'pg-role', text: isUser ? '你' : message.model ?? '助手' }),
      h('div', { class: 'pg-bubble' }, ...(isUser ? [h('div', { class: 'pg-text', text: message.content })] : parts)),
    );
  }

  function composer() {
    const input = h('textarea', {
      class: 'textarea pg-input',
      rows: '2',
      placeholder: '输入消息，Enter 发送，Shift+Enter 换行',
      onInput: () => {
        input.style.height = 'auto';
        input.style.height = `${Math.min(Math.max(input.scrollHeight, 44), 168)}px`;
        sendButton.disabled = session.busy || !input.value.trim();
      },
      onKeydown: (event) => {
        if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
          event.preventDefault();
          void send(input);
        }
      },
    });
    const sendButton = h('button', {
      class: `btn primary pg-send${session.busy ? ' stop' : ''}`,
      type: 'button',
      disabled: !session.busy && !input.value.trim(),
      html: session.busy ? ICONS.stop : ICONS.send,
      title: session.busy ? '停止' : '发送',
      onClick: () => (session.busy ? stop() : void send(input)),
    });
    refs.input = input;
    queueMicrotask(() => input.focus());
    return h('div', { class: 'pg-composer' },
      h('div', { class: 'pg-composer-box' }, input, sendButton),
      h('div', { class: 'pg-composer-meta' },
        h('span', { text: ctx.api.base }),
        h('span', { text: currentModel()?.id ?? '自动选择' }),
      ),
    );
  }

  function clearConversation() {
    stop();
    session.history = [];
    session.draft = null;
    session.error = null;
    render();
  }

  function stop() {
    session.abort?.abort();
  }

  async function send(input) {
    if (session.busy) return;
    const text = input.value.trim();
    if (!text) return;
    input.value = '';
    input.style.height = '';
    session.history.push({ role: 'user', content: text });
    const model = currentModel();
    session.draft = {
      role: 'assistant',
      model: model ? modelTitle(model) : undefined,
      content: '',
      reasoning: '',
    };
    session.busy = true;
    session.error = null;
    session.abort = new AbortController();
    render();

    const draft = session.draft;
    try {
      const result = await ctx.api.streamChat({
        model: model?.id,
        messages: session.history.map(({ role, content }) => ({ role, content })),
        temperature: ctx.state.chatOptions.temperature,
        maxTokens: ctx.state.chatOptions.maxTokens,
        signal: session.abort.signal,
        onDelta: (_delta, content) => {
          draft.content = content;
          patchDraft(draft);
        },
        onReasoning: (_delta, reasoning) => {
          draft.reasoning = reasoning;
          patchDraft(draft);
        },
      });
      draft.content = result.content;
      draft.reasoning = result.reasoning;
    } catch (error) {
      if (error?.name === 'AbortError') {
        session.error = '已停止生成';
      } else {
        session.error = errorMessage(error);
      }
    } finally {
      session.busy = false;
      session.abort = null;
      if (draft.content.trim() || draft.reasoning.trim()) {
        session.history.push({ role: 'assistant', content: draft.content, reasoning: draft.reasoning });
      }
      session.draft = null;
      render();
    }
  }

  function patchDraft(draft) {
    const list = root.querySelector('.pg-messages');
    if (!list) return render();
    const last = list.lastElementChild;
    if (!last || !last.classList.contains('pg-msg')) return render();
    last.replaceWith(messageView(draft));
    refs.list?.scrollTo({ top: refs.list.scrollHeight });
  }

  function onModelChange() {
    if (!refs.select?.isConnected) return render();
    const options = modelOptions();
    refs.select.replaceChildren(
      h('option', { value: '', text: '自动选择' }),
      ...options.map((model) => h('option', { value: model.id, text: model.label })),
    );
    refs.select.value = currentModel()?.id ?? '';
    render();
  }

  render();
  const onModel = () => onModelChange();
  const onNewChat = () => clearConversation();
  const onModels = () => onModelChange();
  document.addEventListener('uniinfer:model', onModel);
  document.addEventListener('uniinfer:new-chat', onNewChat);
  document.addEventListener('uniinfer:models', onModels);

  return () => {
    stop();
    document.removeEventListener('uniinfer:model', onModel);
    document.removeEventListener('uniinfer:new-chat', onNewChat);
    document.removeEventListener('uniinfer:models', onModels);
  };
}
