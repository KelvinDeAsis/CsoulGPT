'use strict';

const LANGUAGES = {en: ['English', 'English'], es: ['Spanish', 'Español'], zh: ['Chinese', '中文']};

const chatList = document.querySelector('#chat-list');
const thread = document.querySelector('#thread');
const welcome = document.querySelector('#welcome');
const scroll = document.querySelector('#scroll');
const composer = document.querySelector('#composer');
const input = document.querySelector('#message');
const languageControl = document.querySelector('.reply-language');
const languageButton = document.querySelector('#reply-language');
const languageCode = document.querySelector('#reply-language-code');
const languageMenu = document.querySelector('#reply-language-menu');
const send = document.querySelector('.send');
const status = document.querySelector('#status');
const toggle = document.querySelector('.sidebar-toggle');

const chats = [];
let active = newChat();

function newChat() {
  return {turns: [], draft: '', busy: false, controller: null, language: 'en'};
}

function languageTag(code) {
  return code === 'zh' ? 'zh-Hans' : code;
}

const languageItems = Object.entries(LANGUAGES).map(([code, [name, nativeName]]) => {
  const item = document.createElement('button');
  item.type = 'button';
  item.value = code;
  item.tabIndex = -1;
  item.setAttribute('role', 'menuitemradio');
  const label = document.createElement('span');
  label.textContent = name;
  if (nativeName !== name) {
    const native = document.createElement('span');
    native.className = 'reply-language-native';
    native.lang = languageTag(code);
    native.textContent = nativeName;
    label.append(' — ', native);
  }
  const check = document.createElement('span');
  check.className = 'reply-language-check';
  check.setAttribute('aria-hidden', 'true');
  check.textContent = '✓';
  item.append(label, check);
  item.addEventListener('click', () => {
    if (active.language !== code) {
      active.language = code;
      const last = active.turns.at(-1);
      if (last?.suggest) {
        delete last.suggest;
        renderThread();
      }
    }
    syncReplyLanguage();
    closeLanguageMenu();
    input.focus();
  });
  languageMenu.append(item);
  return item;
});

function syncReplyLanguage() {
  const code = active.language;
  const label = 'Reply language: ' + (LANGUAGES[code]?.[0] ?? 'English');
  languageButton.setAttribute('aria-label', label);
  languageButton.title = label;
  languageCode.textContent = code.toUpperCase();
  for (const item of languageItems) {
    item.setAttribute('aria-checked', String(item.value === code));
  }
}

function openLanguageMenu() {
  languageMenu.hidden = false;
  languageButton.setAttribute('aria-expanded', 'true');
  const selected = languageItems.find(item => item.value === active.language) ?? languageItems[0];
  selected?.focus();
}

function closeLanguageMenu() {
  languageMenu.hidden = true;
  languageButton.setAttribute('aria-expanded', 'false');
}

languageButton.addEventListener('click', () => {
  if (languageMenu.hidden) openLanguageMenu();
  else {
    closeLanguageMenu();
    languageButton.focus();
  }
});

languageButton.addEventListener('keydown', event => {
  if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
    event.preventDefault();
    openLanguageMenu();
  }
});

languageMenu.addEventListener('keydown', event => {
  const index = languageItems.indexOf(event.target);
  const length = languageItems.length;
  let next;
  switch (event.key) {
    case 'ArrowUp': next = (index + length - 1) % length; break;
    case 'ArrowDown': next = (index + 1) % length; break;
    case 'Home': next = 0; break;
    case 'End': next = length - 1; break;
    case 'Escape':
      event.preventDefault();
      closeLanguageMenu();
      languageButton.focus();
      return;
    case 'Tab':
      closeLanguageMenu();
      languageButton.focus();
      return;
    default: return;
  }
  event.preventDefault();
  languageItems[next].focus();
});

document.addEventListener('click', event => {
  if (!languageMenu.hidden && !languageControl.contains(event.target)) closeLanguageMenu();
});

function hideSidebar() {
  document.body.classList.remove('sidebar-open');
  toggle.setAttribute('aria-expanded', 'false');
}

toggle.addEventListener('click', () => {
  toggle.setAttribute('aria-expanded', String(document.body.classList.toggle('sidebar-open')));
});

function selectChat(chat) {
  active = chat;
  input.value = chat.draft;
  closeLanguageMenu();
  hideSidebar();
  render();
  scroll.scrollTop = scroll.scrollHeight;
  input.focus();
}

document.querySelector('.new').addEventListener('click', () => selectChat(newChat()));

function renderSidebar() {
  chatList.replaceChildren();
  for (const chat of chats) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = chat.turns[0].prompt.replace(/\s+/g, ' ').slice(0, 46);
    if (chat === active) button.setAttribute('aria-current', 'true');
    button.addEventListener('click', () => selectChat(chat));
    chatList.append(button);
  }
}

function inline(node, text) {
  for (const part of text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/g)) {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      const strong = document.createElement('strong');
      strong.textContent = part.slice(2, -2);
      node.append(strong);
    } else if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      const code = document.createElement('code');
      code.textContent = part.slice(1, -1);
      node.append(code);
    } else {
      node.append(part);
    }
  }
}

function formatReply(node, text) {
  let paragraph = null;
  let list = null;
  let code = null;
  for (const line of text.split('\n')) {
    if (line.startsWith('```')) {
      if (code) {
        code = null;
      } else {
        const pre = document.createElement('pre');
        code = document.createElement('code');
        pre.append(code);
        node.append(pre);
      }
      paragraph = list = null;
    } else if (code) {
      code.append(line + '\n');
    } else if (!line.trim()) {
      paragraph = list = null;
    } else {
      const item = line.match(/^\s*(\d+[.)]|[-*])\s+(.*)$/);
      if (item) {
        const tag = /^\d/.test(item[1]) ? 'ol' : 'ul';
        if (list?.localName !== tag) {
          list = document.createElement(tag);
          if (tag === 'ol') list.start = parseInt(item[1], 10);
          node.append(list);
        }
        const li = document.createElement('li');
        inline(li, item[2]);
        list.append(li);
        paragraph = null;
      } else {
        list = null;
        if (!paragraph) {
          paragraph = document.createElement('p');
          node.append(paragraph);
        } else {
          paragraph.append(document.createElement('br'));
        }
        inline(paragraph, line);
      }
    }
  }
}

function messageAction(label, onClick) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'message-action';
  button.lang = 'en';
  button.textContent = label;
  button.addEventListener('click', onClick);
  return button;
}

function renderThread() {
  const nearBottom = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 80;
  const last = active.turns.at(-1);
  thread.hidden = !last;
  welcome.hidden = Boolean(last);
  thread.replaceChildren();
  for (const turn of active.turns) {
    const user = document.createElement('div');
    user.className = 'user';
    user.textContent = turn.prompt;
    const reply = document.createElement('article');
    reply.className = 'assistant';
    reply.lang = languageTag(turn.language);
    reply.setAttribute('aria-label', 'CsoulGPT reply');
    const text = turn.answer + (turn.stream ? (turn.answer ? '\n' : '') + turn.stream : '');
    if (active.busy && turn === last) {
      const streaming = document.createElement('p');
      streaming.className = 'streaming';
      streaming.textContent = text || '…';
      reply.append(streaming);
    } else {
      formatReply(reply, text);
      if (turn === last && (turn.truncated || turn.stopped || turn.error)) {
        const label = turn.error || !turn.answer ? 'Retry' : 'Continue';
        reply.append(messageAction(label, () => requestReply(active, turn)));
      }
      if (turn === last && turn.answer && !turn.error && turn.suggest) {
        const code = turn.suggest;
        reply.append(messageAction(`Reply in ${LANGUAGES[code][0]} instead?`, async () => {
          const chat = active;
          const previous = {answer: turn.answer, language: turn.language, truncated: turn.truncated};
          chat.language = turn.language = code;
          turn.answer = '';
          await requestReply(chat, turn);
          if (turn.answer) return;
          // Keep the original reply when the new one fails or is stopped before any text.
          Object.assign(turn, previous, {suggest: code, notice: turn.error || 'Reply stopped.', error: '', stopped: false});
          if (active === chat) render();
        }));
      }
    }
    thread.append(user, reply);
  }
  if (nearBottom) scroll.scrollTop = scroll.scrollHeight;
}

function syncComposer() {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight + 1, 150) + 'px';
  send.disabled = !active.busy && !active.draft.trim();
  send.classList.toggle('stop', active.busy);
  send.setAttribute('aria-label', active.busy ? 'Stop reply' : 'Send message');
  const last = active.turns.at(-1);
  if (active.busy) status.textContent = 'CsoulGPT is replying…';
  else if (last?.stopped) status.textContent = 'Reply stopped.';
  else status.textContent = last?.error || last?.notice || (last?.truncated ? 'Reply reached the token limit.' : '');
}

function render() {
  renderSidebar();
  renderThread();
  syncComposer();
  syncReplyLanguage();
}

function appendSegment(turn, segment) {
  if (segment) turn.answer = turn.answer ? turn.answer + '\n' + segment : segment;
}

async function requestReply(chat, turn, {allowSuggestion = false} = {}) {
  if (chat.busy) return;
  chat.busy = true;
  const controller = new AbortController();
  chat.controller = controller;
  delete turn.suggest;
  delete turn.notice;
  turn.stopped = false;
  turn.truncated = false;
  turn.error = '';
  turn.stream = '';
  render();
  scroll.scrollTop = scroll.scrollHeight;

  const history = chat.turns.slice(0, -1)
    .filter(item => item.answer)
    .flatMap(item => [
      {role: 'user', content: item.prompt},
      {role: 'assistant', content: item.answer},
    ]);
  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      signal: controller.signal,
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt: turn.prompt, history, partial: turn.answer || null, language: turn.language}),
    });
    if (!response.ok || !response.body) throw new Error('Could not connect to CsoulGPT. Try again.');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let finished = false;
    try {
      while (!finished) {
        const {value, done} = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, {stream: true});
        const lines = buffer.split('\n');
        buffer = lines.pop();
        for (const line of lines) {
          const event = JSON.parse(line);
          if (event.error) throw new Error(event.error);
          if (event.done) {
            const segment = turn.stream.trim();
            if (!segment) throw new Error('The model returned no answer. Try again.');
            appendSegment(turn, segment);
            turn.truncated = Boolean(event.truncated);
            const {suggest} = event;
            if (allowSuggestion && chat.language === turn.language && typeof suggest === 'string' &&
                Object.hasOwn(LANGUAGES, suggest) && suggest !== turn.language) {
              turn.suggest = suggest;
            }
            finished = true;
            break;
          }
          turn.stream += event.text;
        }
        if (active === chat && !finished) renderThread();
      }
    } finally {
      await reader.cancel().catch(() => {});
    }
    if (!finished) throw new Error('The reply was interrupted. Try again.');
  } catch (error) {
    if (controller.signal.aborted) {
      turn.stopped = true;
      appendSegment(turn, turn.stream.trim());
    } else {
      turn.error = error.message === 'Failed to fetch' ? 'Could not connect to CsoulGPT. Try again.' : error.message;
    }
  } finally {
    turn.stream = '';
    chat.controller = null;
    chat.busy = false;
    if (active === chat) {
      render();
      if (!languageControl.contains(document.activeElement)) input.focus();
    }
  }
}

input.addEventListener('input', () => {
  active.draft = input.value;
  syncComposer();
});

input.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!active.busy && !send.disabled) composer.requestSubmit();
  }
});

function formatLetterCount(count, language) {
  if (language === 'zh') return `共 ${count} 个字母或汉字。`;
  if (language === 'es') return `${count} ${count === 1 ? 'letra' : 'letras'}.`;
  return `${count} ${count === 1 ? 'letter' : 'letters'}.`;
}

composer.addEventListener('submit', event => {
  event.preventDefault();
  if (active.busy) {
    active.controller.abort();
    return;
  }
  const prompt = active.draft.trim();
  if (!prompt) return;
  if (!active.turns.length) chats.unshift(active);
  const previousReply = active.turns.findLast(item => item.answer)?.answer;
  const letterCountRequest = prompt.match(/^(?:count (?:the )?(?:total |number of )?letters|how many letters(?: are(?: there)?)?)\b(.*?)[.!?]*$/i);
  const countTarget = letterCountRequest?.[1].trim();
  const previousReplyTarget = /^in (?:it|the whole thing|(?:your|the) (?:last |previous )?(?:answer|reply|response|essay))$/i;
  const turn = {prompt, answer: '', stream: '', truncated: false, stopped: false, error: '', language: active.language};
  active.turns.push(turn);
  active.draft = input.value = '';
  if (previousReply && (countTarget === '' || previousReplyTarget.test(countTarget))) {
    const count = previousReply.match(/\p{L}/gu)?.length ?? 0;
    turn.answer = formatLetterCount(count, turn.language);
    render();
    scroll.scrollTop = scroll.scrollHeight;
    input.focus();
    return;
  }
  requestReply(active, turn, {allowSuggestion: true});
});

render();
