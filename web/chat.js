'use strict';

function clipTitle(prompt, segmenter = titleSegmenter) {
  const title = prompt.replace(/\s+/g, ' ');
  const units = segmenter ? segmenter.segment(title) : title;
  let clipped = '';
  let count = 0;
  for (const unit of units) {
    if (count === 46) break;
    clipped += segmenter ? unit.segment : unit;
    count++;
  }
  return clipped;
}

const titleSegmenter = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter() : null;

// Server MAX_REQUEST_BYTES is 1 MiB; the rest of the body (prompt, partial) fits in the slack.
const HISTORY_CAP_BYTES = 900 * 1024;

function buildRequestBody({prompt, history, partial, language, lookup, chat, turnId, wasLookup}) {
  const request = {prompt, history: [], partial, language};
  if (lookup === true) request.lookup = true;
  else if (wasLookup === true) request.was_lookup = true;  // saved as a lookup, though sent without excerpts
  if (typeof chat === 'string') request.chat = chat;  // the saved chat this turn belongs to
  if (typeof turnId === 'string') request.turn = turnId;  // a continued or restarted turn replaces its saved reply
  const emptyBody = JSON.stringify(request);
  const encoder = new TextEncoder();
  let size = encoder.encode(emptyBody).length;
  if (size > 1_000_000) throw new Error('That message is too long. Shorten it and try again.');

  // Keep the newest suffix of complete exchanges, including JSON's comma separators.
  let start = history.length;
  while (start > 0 && size < HISTORY_CAP_BYTES) {
    const exchange = JSON.stringify(history.slice(start - 2, start));
    const extra = encoder.encode(exchange).length - (start === history.length ? 2 : 1);
    if (size + extra > HISTORY_CAP_BYTES) break;
    start -= 2;
    size += extra;
  }
  if (start === history.length && start === 0) return emptyBody;
  // history_offset = messages left out of the front (always even); omitted when nothing was dropped.
  const kept = {...request, history: history.slice(start)};
  if (start > 0) kept.history_offset = start;
  return JSON.stringify(kept);
}

// The status line while a reply is in flight; the server says "compacting" while it summarizes older messages.
function busyStatus(compacting) {
  return compacting ? 'Summarizing earlier messages…' : 'CsoulGPT is replying…';
}

// A saved chat id, made here so the first reply's file is known even if its done event never arrives.
function newChatId(date = new Date()) {
  const time = date.toISOString();
  const random = Array.from(crypto.getRandomValues(new Uint8Array(3)), byte => byte.toString(16).padStart(2, '0')).join('');
  return `${time.slice(0, 10).replaceAll('-', '')}-${time.slice(11, 19).replaceAll(':', '')}-${random}`;
}

if (typeof module !== 'undefined') module.exports = {buildRequestBody, busyStatus, clipTitle, newChatId, HISTORY_CAP_BYTES};
else startChat();

function startChat() {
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
  const lookupButton = document.querySelector('#lookup');
  const send = document.querySelector('.send');
  const status = document.querySelector('#status');
  const toggle = document.querySelector('.sidebar-toggle');

  const chats = [];
  let active = newChat();
  let lookupAvailable = false;

  function newChat() {
    return {turns: [], draft: '', busy: false, controller: null, language: 'en', savedId: newChatId()};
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
        if (last?.suggest) delete last.suggest;
        renderThread();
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
      button.textContent = clipTitle(chat.turns[0].prompt);
      if (chat === active) button.setAttribute('aria-current', 'true');
      button.addEventListener('click', () => selectChat(chat));
      chatList.append(button);
    }
  }

  function renderInline(node, runs) {
    for (const run of runs) {
      let element;
      if (run.type === 'link') {
        element = document.createElement('a');
        element.href = run.href;
        element.target = '_blank';
        element.rel = 'noopener noreferrer';
        element.referrerPolicy = 'no-referrer';
      } else {
        element = document.createElement(run.type === 'text' ? 'span' : run.type);
        if (run.type === 'text') element.className = 'reply-text';
      }
      if (run.children) renderInline(element, run.children);
      else element.textContent = run.text;
      node.append(element);
    }
  }

  function renderTableRow(section, cells, align, header = false) {
    const row = document.createElement('tr');
    for (const [column, runs] of cells.entries()) {
      const cell = document.createElement(header ? 'th' : 'td');
      if (header) cell.scope = 'col';
      if (align[column]) cell.style.textAlign = align[column];
      renderInline(cell, runs);
      row.append(cell);
    }
    section.append(row);
  }

  function renderBlocks(node, blocks) {
    for (const block of blocks) {
      let element;
      switch (block.type) {
        case 'paragraph':
          element = document.createElement('p');
          renderInline(element, block.inline);
          break;
        case 'heading':
          element = document.createElement('h' + Math.min(6, block.level + 2));
          renderInline(element, block.inline);
          break;
        case 'list':
          element = document.createElement(block.ordered ? 'ol' : 'ul');
          if (block.ordered) element.start = block.start;
          for (const item of block.items) {
            const li = document.createElement('li');
            renderInline(li, item.inline);
            renderBlocks(li, item.children);
            element.append(li);
          }
          break;
        case 'code': {
          element = document.createElement('pre');
          const code = document.createElement('code');
          code.textContent = block.text;
          element.append(code);
          break;
        }
        case 'hr':
          element = document.createElement('hr');
          break;
        case 'quote':
          element = document.createElement('blockquote');
          renderBlocks(element, block.blocks);
          break;
        case 'table': {
          element = document.createElement('div');
          element.className = 'table-wrap';
          const table = document.createElement('table');
          const head = document.createElement('thead');
          const body = document.createElement('tbody');
          renderTableRow(head, block.header, block.align, true);
          for (const row of block.rows) renderTableRow(body, row, block.align);
          table.append(head, body);
          element.append(table);
          break;
        }
      }
      node.append(element);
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

  const parsedReplies = new WeakMap();

  function renderThread() {
    const chat = active;
    const nearBottom = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 80;
    const last = chat.turns.at(-1);
    thread.hidden = !last;
    welcome.hidden = Boolean(last);
    thread.replaceChildren();
    for (const turn of chat.turns) {
      const user = document.createElement('div');
      user.className = 'user';
      user.textContent = turn.prompt;
      const reply = document.createElement('article');
      reply.className = 'assistant';
      reply.lang = languageTag(turn.language);
      reply.setAttribute('aria-label', 'CsoulGPT reply');
      const text = turn.answer + (turn.stream ? (turn.answer ? '\n' : '') + turn.stream : '');
      if (chat.busy && turn === last) {
        const streaming = document.createElement('p');
        streaming.className = 'streaming';
        streaming.textContent = text || '…';
        reply.append(streaming);
      } else {
        let parsed = parsedReplies.get(turn);
        if (parsed?.text !== text) {
          parsed = {text, blocks: window.CsoulMarkdown.parseReply(text)};
          parsedReplies.set(turn, parsed);
        }
        renderBlocks(reply, parsed.blocks);
        if (turn.answer && turn.note) {
          const note = document.createElement('p');
          note.className = 'lookup-note';
          note.lang = 'en';
          note.textContent = turn.note;
          reply.append(note);
        }
        let restartLanguage;
        if (turn === last && (turn.truncated || turn.stopped || turn.error)) {
          const retry = turn.error || !turn.answer;
          if (!retry && chat.language !== turn.language) {
            const code = restartLanguage = chat.language;
            reply.append(messageAction(`Reply in ${LANGUAGES[code][0]}`, () => restartReply(chat, turn, code)));
          } else {
            reply.append(messageAction(retry ? 'Retry' : 'Continue', () => {
              if (retry) turn.language = chat.language;
              requestReply(chat, turn);
            }));
          }
        }
        if (turn === last && turn.answer && !turn.error && turn.suggest && turn.suggest !== restartLanguage) {
          const code = turn.suggest;
          reply.append(messageAction(`Reply in ${LANGUAGES[code][0]} instead?`, () => restartReply(chat, turn, code)));
        }
      }
      thread.append(user, reply);
    }
    if (nearBottom) scroll.scrollTop = scroll.scrollHeight;
  }

  async function restartReply(chat, turn, code) {
    if (chat.busy) return;
    const {answer, language, truncated, stopped, suggest, note, sources, withoutExcerpts} = turn;
    chat.language = turn.language = code;
    turn.answer = '';
    await requestReply(chat, turn);
    if (turn.answer) return;
    // Keep the original reply when the new one fails or is stopped before any text.
    Object.assign(turn, {answer, language, truncated, stopped, note, sources, notice: turn.error || 'Reply stopped.', error: ''});
    if (withoutExcerpts) turn.withoutExcerpts = true;
    if (suggest) turn.suggest = suggest;
    if (active === chat) render();
  }

  function syncComposer() {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight + 1, 150) + 'px';
    const hasDraft = Boolean(active.draft.trim());
    send.disabled = !active.busy && !hasDraft;
    lookupButton.disabled = !lookupAvailable || active.busy || !hasDraft;
    send.classList.toggle('stop', active.busy);
    send.setAttribute('aria-label', active.busy ? 'Stop reply' : 'Send message');
    const last = active.turns.at(-1);
    if (active.busy) status.textContent = busyStatus(last?.compacting);
    else status.textContent = last?.error || last?.notice ||
      (last?.stopped ? 'Reply stopped.' : last?.truncated ? 'Reply reached the token limit.' : '');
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
    turn.compacting = false;
    if (!turn.answer) {
      delete turn.note;
      delete turn.sources;
      delete turn.withoutExcerpts;
    }
    render();
    scroll.scrollTop = scroll.scrollHeight;

    const history = chat.turns.slice(0, -1)
      .filter(item => item.answer)
      .flatMap(item => [
        {role: 'user', content: item.prompt},
        {role: 'assistant', content: item.answer},
      ]);
    try {
      // A reply that was retried without excerpts continues without them too.
      const lookup = turn.lookup && !(turn.answer && turn.withoutExcerpts);
      const body = buildRequestBody({
        prompt: turn.prompt, history, partial: turn.answer || null, language: turn.language, lookup, chat: chat.savedId, turnId: turn.id, wasLookup: Boolean(turn.lookup),
      });
      const response = await fetch('/api/chat', {
        method: 'POST',
        signal: controller.signal,
        headers: {'Content-Type': 'application/json'},
        body,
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
            if (!event) continue;
            if (event.error) throw new Error(event.error);
            if (event.status === 'compacting') {
              turn.compacting = true;
              if (active === chat) syncComposer();
              continue;
            }
            if (event.done) {
              const segment = turn.stream.trim();
              if (!segment) throw new Error('The model returned no answer. Try again.');
              appendSegment(turn, segment);
              turn.truncated = Boolean(event.truncated);
              if (typeof event.chat === 'string') chat.savedId = event.chat;
              const {suggest} = event;
              if (allowSuggestion && chat.language === turn.language && typeof suggest === 'string' &&
                  Object.hasOwn(LANGUAGES, suggest) && suggest !== turn.language) {
                turn.suggest = suggest;
              }
              finished = true;
              break;
            }
            if (turn.lookup && Array.isArray(event.sources)) {
              // A continuation may drop excerpts to make room; the reply as a whole keeps its first note.
              if (turn.answer && turn.note) continue;
              turn.sources = event.sources;
              turn.note = typeof event.note === 'string' ? event.note : '';
              // The model found the excerpts did not answer and was asked again without them.
              if (event.without_excerpts === true) turn.withoutExcerpts = true;
            } else if (typeof event.text === 'string') {
              turn.stream += event.text;
              if (turn.compacting) {
                turn.compacting = false;
                if (active === chat) syncComposer();
              }
            }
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
      turn.compacting = false;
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

  function newTurnId() {
    if (typeof crypto.randomUUID === 'function') return crypto.randomUUID();
    return Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('');
  }

  function sendDraft(lookup) {
    const prompt = active.draft.trim();
    if (!prompt || active.busy) return;
    if (!active.turns.length) chats.unshift(active);
    const turn = {
      id: newTurnId(), prompt, answer: '', stream: '', truncated: false, stopped: false, error: '', language: active.language, lookup,
    };
    active.turns.push(turn);
    active.draft = input.value = '';
    requestReply(active, turn, {allowSuggestion: true});
  }

  composer.addEventListener('submit', event => {
    event.preventDefault();
    if (active.busy) active.controller.abort();
    else sendDraft(false);
  });

  lookupButton.addEventListener('click', () => {
    if (lookupAvailable) sendDraft(true);
  });

  async function checkKnowledge() {
    const unavailable = 'Offline lookup is unavailable.';
    try {
      const response = await fetch('/api/knowledge');
      if (!response.ok) throw new Error(unavailable);
      const {available, message} = await response.json();
      lookupAvailable = available === true;
      lookupButton.title = lookupAvailable ? 'Look up this message in the offline encyclopedia' : message || unavailable;
    } catch {
      lookupButton.title = unavailable;
    }
    syncComposer();
  }

  render();
  checkKnowledge();
}
