'use strict';

const SESSION_KEY_STORAGE = 'csoulgpt.sessionKey';

function validSessionKey(key) {
  return typeof key === 'string' && /^[A-Za-z0-9_-]{20,100}$/.test(key) ? key : null;
}

function sessionKeyFromHash(hash) {
  const keys = new URLSearchParams(hash.slice(1)).getAll('key');
  return keys.length === 1 ? validSessionKey(keys[0]) : null;
}

function readSessionKey(location, history, getStorage) {
  const {hash, pathname, search} = location;
  const key = sessionKeyFromHash(hash);
  if (hash) history.replaceState(null, '', pathname + search);
  try {
    if (key) getStorage().setItem(SESSION_KEY_STORAGE, key);
    else if (!hash) return validSessionKey(getStorage().getItem(SESSION_KEY_STORAGE));
  } catch {
    // Keep the launch key in memory when the browser blocks storage.
  }
  return key;
}

// Added when the page cannot reach the server at all: after a restart it listens on a new address.
const REOPEN_HINT = ' If you closed CsoulGPT, open it again from its window.';

function isConnectionError(error) {
  return /failed to fetch|networkerror|load failed|connection refused|econnrefused|fetch failed/i.test(error?.message ?? '') ||
    error?.cause?.code === 'ECONNREFUSED';
}

function createApiSession(key, fetchRequest = globalThis.fetch, onSessionLost = () => {}) {
  let sessionLost = !key;
  let hasConnected = false;

  function expireSession() {
    if (sessionLost) return;
    sessionLost = true;
    onSessionLost();
  }

  async function apiFetch(path, options = {}) {
    if (sessionLost) throw new Error('The CsoulGPT session has expired.');
    const headers = new Headers(options.headers);
    headers.set('X-CsoulGPT-Key', key);
    const request = {...options, headers, redirect: 'error'};
    if ((options.method ?? 'GET').toUpperCase() === 'GET') request.cache = 'no-store';
    let response;
    try {
      response = await fetchRequest(path, request);
    } catch (error) {
      // A refused connection can be a brief outage, so it never expires the page; only a refused key (403) does.
      if (hasConnected && !options.signal?.aborted && isConnectionError(error) && path !== '/api/knowledge') {
        await checkConnection();
      }
      throw error;
    }
    if (response.status === 403) expireSession();
    else if (response.ok) hasConnected = true;
    return response;
  }

  async function checkConnection() {
    if (!hasConnected || sessionLost) return;
    try {
      await apiFetch('/api/knowledge', {signal: AbortSignal.timeout(5000)});
    } catch {
      // apiFetch handles session loss. Other probe failures leave the session usable.
    }
  }

  return {apiFetch, checkConnection, get sessionLost() { return sessionLost; }};
}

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

function buildRequestBody({prompt, history, partial, lookup, chat, turnId, wasLookup, revision}) {
  const request = {prompt, history: [], partial};
  if (lookup === true) request.lookup = true;
  else if (wasLookup === true) request.was_lookup = true;  // saved as a lookup, though sent without excerpts
  if (typeof chat === 'string') {
    request.chat = chat;
    request.revision = revision ?? null;  // null asserts that the id is new
  }
  if (typeof turnId === 'string') request.turn = turnId;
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

function mergeChatRows(savedRows, liveRows) {
  const rows = new Map();
  for (const row of savedRows) {
    if (row?.source === 'browser' && typeof row.id === 'string' && typeof row.title === 'string') {
      rows.set(row.id, row);
    }
  }
  for (const row of liveRows) rows.set(row.id, row);
  return [...rows.values()].sort((a, b) => {
    const updatedA = Date.parse(a.updated) || 0;
    const updatedB = Date.parse(b.updated) || 0;
    return updatedB - updatedA || b.id.localeCompare(a.id);
  });
}

const chatDateTime = new Intl.DateTimeFormat(undefined, {dateStyle: 'short', timeStyle: 'medium'});
const localChatTime = stamp => {
  const time = Date.parse(stamp);
  return Number.isFinite(time) ? chatDateTime.format(time) : 'Date unavailable';
};

function chatRowLabels(rows, formatTime = localChatTime) {
  const byTitle = new Map();
  for (const row of rows) {
    const title = row.title || 'Untitled chat';
    if (!byTitle.has(title)) byTitle.set(title, []);
    byTitle.get(title).push(row);
  }
  const labels = new Map();
  for (const [title, group] of byTitle) {
    if (group.length === 1) {
      labels.set(group[0].id, title);
      continue;
    }
    const byDate = new Map();
    for (const row of group) {
      const date = formatTime(row.updated);
      if (!byDate.has(date)) byDate.set(date, []);
      byDate.get(date).push(row.id);
    }
    for (const [date, ids] of byDate) {
      const datedTitle = `${title} · ${date}`;
      if (ids.length === 1) {
        labels.set(ids[0], datedTitle);
        continue;
      }
      const counts = new Map();
      for (const id of ids) {
        const suffix = id.slice(-6);
        counts.set(suffix, (counts.get(suffix) ?? 0) + 1);
      }
      for (const id of ids) {
        const suffix = id.slice(-6);
        labels.set(id, datedTitle + ' · ' + (counts.get(suffix) === 1 ? suffix : id));
      }
    }
  }
  return labels;
}

function reconstructSavedTurns(messages) {
  if (!Array.isArray(messages) || messages.length % 2) throw new Error('Invalid saved messages.');
  const turns = [];
  for (let index = 0; index < messages.length; index += 2) {
    const user = messages[index];
    const assistant = messages[index + 1];
    if (user?.role !== 'user' || assistant?.role !== 'assistant' ||
        typeof user.content !== 'string' || typeof assistant.content !== 'string') {
      throw new Error('Invalid saved messages.');
    }
    turns.push({
      id: user.turn, prompt: user.content, answer: assistant.content, historyAnswer: assistant.content,
      truncated: assistant.truncated === true, lookup: user.lookup === true, saved: true,
    });
  }
  return turns;
}

function isCurrentSavedSelection(token, currentToken, active, chat) {
  return token === currentToken && active === chat;
}

function isSavedChatDetail(chat, id) {
  return chat?.source === 'browser' && chat.id === id &&
    typeof chat.revision === 'string' && chat.revision.length === 64 && /^[0-9a-f]+$/i.test(chat.revision);
}

function buildTurnRequest(chat, turn) {
  const history = chat.turns.slice(0, -1)
    .filter(item => typeof item.historyAnswer === 'string')
    .flatMap(item => [
      {role: 'user', content: item.prompt},
      {role: 'assistant', content: item.historyAnswer},
    ]);
  // A reply retried without excerpts continues without them too.
  const lookup = turn.lookup && !(turn.answer && turn.withoutExcerpts);
  return buildRequestBody({
    prompt: turn.prompt, history, partial: turn.answer || null, lookup, chat: chat.savedId,
    turnId: turn.id, wasLookup: Boolean(turn.lookup), revision: chat.revision,
  });
}

function isSavedCutoff(turn, last) {
  return turn === last && turn?.saved === true && turn.truncated === true;
}

// Keeps everything the page holds that the saved chat does not: the failed prompt, the whole unsaved answer
// (text kept from a stopped reply as well as text still streaming), and any earlier recovered exchange.
function captureConflict(turn, draft, previous = null, unsavedTurns = []) {
  // Earlier turns of this page that never reached the saved chat (stopped or failed) are kept too.
  const parts = [...unsavedTurns.filter(item => item !== turn), turn].map(item => ({
    prompt: item.prompt,
    answer: [item.answer, item.stream.trim() || item.unsaved].filter(Boolean).join('\n'),
  }));
  const join = (first, second) => (!second || first?.includes(second) ? first || '' : first ? `${first}\n\n${second}` : second);
  let prompt = previous?.prompt || '';
  let answer = previous?.answer || '';
  for (const part of parts) {
    prompt = join(prompt, part.prompt);
    answer = join(answer, part.answer);
  }
  return {
    conflict: 'This chat changed or is no longer available, possibly in another tab.',
    recovery: {prompt, answer, draft},
    copyStatus: '', copyText: '',
  };
}

function restoreSavedChat(saved) {
  return {
    turns: reconstructSavedTurns(saved.messages), revision: saved.revision, language: saved.language,
    updated: saved.updated, readOnly: false, conflict: '', historyRetry: false, historyStatus: '',
  };
}

// True when the saved chat holds this turn but another turn was saved after it, so this page is behind.
function savedTurnIsBehind(saved, turn) {
  if (!turn.id) return false;
  const turns = reconstructSavedTurns(saved.messages);
  const at = turns.findIndex(item => item.id === turn.id && item.prompt === turn.prompt);
  return at >= 0 && at < turns.length - 1;
}

function matchingSavedTurn(saved, turn, revision) {
  // A live continuation can have the same id as the cut-off reply already on disk.
  if (!turn.id || saved.revision === revision) return;
  const [last] = reconstructSavedTurns(saved.messages.slice(-2));
  if (last?.id === turn.id && last.prompt === turn.prompt && last.answer !== turn.historyAnswer) return last;
}

if (typeof module !== 'undefined') {
  module.exports = {
    sessionKeyFromHash, readSessionKey, createApiSession,
    buildRequestBody, busyStatus, clipTitle, newChatId, HISTORY_CAP_BYTES, mergeChatRows,
    chatRowLabels, reconstructSavedTurns, isCurrentSavedSelection, isSavedChatDetail,
    buildTurnRequest, isSavedCutoff, captureConflict, restoreSavedChat, matchingSavedTurn, savedTurnIsBehind,
  };
} else startChat();

function startChat() {
  const key = readSessionKey(location, history, () => sessionStorage);
  const apiSession = createApiSession(key, fetch, render);
  const {apiFetch, checkConnection} = apiSession;
  const chatList = document.querySelector('#chat-list');
  const listStatus = document.querySelector('#history-status');
  const listRetry = document.querySelector('#history-retry');
  const listSkipped = document.querySelector('#history-skipped');
  const thread = document.querySelector('#thread');
  const welcome = document.querySelector('#welcome');
  const scroll = document.querySelector('#scroll');
  const composer = document.querySelector('#composer');
  const input = document.querySelector('#message');
  const lookupButton = document.querySelector('#lookup');
  const send = document.querySelector('.send');
  const status = document.querySelector('#status-text');
  const sessionBanner = document.querySelector('#session-banner');
  const detailRetry = document.querySelector('#detail-retry');
  const conflictPanel = document.querySelector('#conflict-panel');
  const reloadChat = document.querySelector('#reload-chat');
  const copyMessage = document.querySelector('#copy-message');
  const copyText = document.querySelector('#copy-text');
  const unsavedExchange = document.querySelector('#unsaved-exchange');
  const unsavedPrompt = document.querySelector('#unsaved-prompt');
  const unsavedAnswer = document.querySelector('#unsaved-answer');
  const toggle = document.querySelector('.sidebar-toggle');

  const liveChats = new Set();
  let savedRows = [];
  let listLoading = false;
  let active = newChat();
  let selection = 0;
  let openedTitle = '';
  let lookupAvailable = false;
  let savingEnabled = true;

  function newChat(savedId = newChatId()) {
    return {
      turns: [], draft: '', busy: false, controller: null, savedId, revision: null,
      conflict: false, updated: new Date().toISOString(),
    };
  }

  function hideSidebar() {
    document.body.classList.remove('sidebar-open');
    toggle.setAttribute('aria-expanded', 'false');
  }

  toggle.addEventListener('click', () => {
    toggle.setAttribute('aria-expanded', String(document.body.classList.toggle('sidebar-open')));
  });

  function selectChat(chat, title = '') {
    selection++;
    active = chat;
    openedTitle = title;
    input.value = chat.draft;
    unsavedExchange.open = apiSession.sessionLost && Boolean(chat.recovery);
    hideSidebar();
    render();
    if (chat.conflict && !reloadChat.disabled) reloadChat.focus();
    else if (title || chat.readOnly) {
      thread.focus({preventScroll: true});
      scroll.scrollTop = chat.readOnly ? 0 : scroll.scrollHeight;
    } else input.focus();
  }

  document.querySelector('.new').addEventListener('click', () => selectChat(newChat()));

  function renderSidebar() {
    const liveRows = [...liveChats].map(chat => ({
      id: chat.savedId, title: chat.title ?? (chat.turns.length ? clipTitle(chat.turns[0].prompt) : 'Draft chat'),
      updated: chat.updated, chat,
    }));
    const rows = mergeChatRows(savedRows, liveRows);
    const labels = chatRowLabels(rows);
    const focusedId = document.activeElement?.dataset.chatId;
    const buttons = document.createDocumentFragment();
    let focusedButton;
    for (const row of rows) {
      const title = labels.get(row.id);
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.chatId = row.id;
      button.textContent = title;
      button.disabled = apiSession.sessionLost && !row.chat;
      if (row.id === active.savedId) button.setAttribute('aria-current', 'true');
      button.addEventListener('click', () => {
        if (row.chat) selectChat(row.chat, title);
        else openSavedChat(row);
      });
      if (row.id === focusedId) focusedButton = button;
      buttons.append(button);
    }
    chatList.replaceChildren(buttons);
    if (focusedButton) focusedButton.focus({preventScroll: true});
  }

  async function loadSavedChats() {
    if (apiSession.sessionLost || listLoading) return;
    listLoading = true;
    listStatus.textContent = 'Loading saved chats…';
    let response;
    try {
      response = await apiFetch('/api/chats');
      if (!response.ok) throw new Error();
      const {saving, chats, problem, skipped} = await response.json();
      if (apiSession.sessionLost) return;
      if (typeof saving !== 'boolean' || !Array.isArray(chats)) throw new Error();
      savingEnabled = saving;
      savedRows = saving && !problem ? chats : [];
      if (!saving) listStatus.textContent = 'Saving is off, so earlier chats are not shown.';
      else if (problem === 'unreadable') listStatus.textContent = 'The saved chats folder could not be read. Check the folder and try again.';
      else listStatus.textContent = '';
      listRetry.hidden = !saving || problem !== 'unreadable';
      listSkipped.textContent = saving && skipped > 0 ? `${skipped} saved files could not be read.` : '';
      renderSidebar();
    } catch (error) {
      if (response && isConnectionError(error)) await checkConnection();
      if (!apiSession.sessionLost) {
        listStatus.textContent = 'Saved chats could not be loaded. Try again.' + (isConnectionError(error) ? REOPEN_HINT : '');
        listRetry.hidden = false;
      }
    } finally {
      listLoading = false;
      if (apiSession.sessionLost) listStatus.textContent = '';
    }
  }

  function openSavedChat(row) {
    if (apiSession.sessionLost) return;
    const chat = {
      ...newChat(row.id), title: row.title, readOnly: true,
    };
    selectChat(chat);
    loadChatDetail(chat);
  }

  async function fetchSavedChat(id, signal) {
    const response = await apiFetch('/api/chats/' + encodeURIComponent(id), {signal});
    if (response.status === 404) return null;
    if (!response.ok) throw new Error();
    const saved = await response.json();
    if (!isSavedChatDetail(saved, id)) throw new Error();
    return saved;
  }

  async function loadChatDetail(chat) {
    if (apiSession.sessionLost || chat.reloading) return;
    const token = selection;
    const isCurrent = () => isCurrentSavedSelection(token, selection, active, chat);
    const recovering = Boolean(chat.conflict);
    const missing = 'This chat was deleted or is no longer available.';
    chat.reloading = true;
    if (recovering) chat.copyStatus = '';
    syncComposer();
    try {
      const saved = await fetchSavedChat(chat.savedId);
      if (apiSession.sessionLost || !isCurrent()) return;
      if (!saved) {
        if (recovering) chat.conflict = missing;
        else {
          chat.historyStatus = missing;
          chat.historyRetry = false;
        }
        return;
      }
      Object.assign(chat, restoreSavedChat(saved));
      chat.title = saved.title || chat.title || 'Untitled chat';
      liveChats.add(chat);
      openedTitle = chat.title;
      render();
      scroll.scrollTop = recovering ? scroll.scrollHeight : 0;
      if (recovering) input.focus();
    } catch (error) {
      if (apiSession.sessionLost || !isCurrent()) return;
      const hint = isConnectionError(error) ? REOPEN_HINT : '';
      if (recovering) chat.conflict = 'This chat could not be reloaded. Try again.' + hint;
      else {
        chat.historyStatus = 'This saved chat could not be read. Try again.' + hint;
        chat.historyRetry = true;
      }
    } finally {
      chat.reloading = false;
      if (active === chat) {
        syncComposer();
        if (recovering && isCurrent() && chat.conflict && !reloadChat.disabled && document.activeElement === document.body) reloadChat.focus();
      }
    }
  }

  listRetry.addEventListener('click', loadSavedChats);
  detailRetry.addEventListener('click', () => loadChatDetail(active));
  reloadChat.addEventListener('click', () => loadChatDetail(active));
  copyMessage.addEventListener('click', async () => {
    const chat = active;
    const token = selection;
    const {prompt, draft} = chat.recovery;
    const text = draft ? `${prompt}\n\n${draft}` : prompt;
    try {
      await navigator.clipboard.writeText(text);
      chat.copyStatus = 'Message copied.';
      chat.copyText = '';
    } catch {
      chat.copyStatus = 'Copy the selected text.';
      chat.copyText = text;
    }
    if (!isCurrentSavedSelection(token, selection, active, chat)) return;
    syncComposer();
    if (chat.copyText) {
      copyText.focus();
      copyText.select();
    }
  });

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
    thread.hidden = !last && !chat.readOnly && !openedTitle;
    welcome.hidden = Boolean(last || chat.readOnly);
    thread.replaceChildren();
    for (const turn of chat.turns) {
      const user = document.createElement('div');
      user.className = 'user';
      user.textContent = turn.prompt;
      const reply = document.createElement('article');
      reply.className = 'assistant';
      // A saved reply carries no language label: older chats hold other languages and the label would be wrong.
      if (!turn.saved) reply.lang = 'en';
      reply.setAttribute('aria-label', 'CsoulGPT reply');
      const segment = turn.stream || turn.unsaved;
      const text = turn.answer + (segment ? (turn.answer ? '\n' : '') + segment : '');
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
        if (turn.saved && turn.truncated) {
          const note = document.createElement('p');
          note.className = 'reply-note';
          note.lang = 'en';
          note.textContent = 'This answer was cut off when it was saved.';
          reply.append(note);
          if (!apiSession.sessionLost && !chat.conflict && isSavedCutoff(turn, last)) {
            reply.append(messageAction('Finish this answer', () => sendTurn('Continue your previous answer.', false)));
          }
        }
        if (!apiSession.sessionLost && !turn.saved && !chat.conflict && turn === last && (turn.truncated || turn.stopped || turn.error)) {
          const retry = turn.error || !turn.answer;
          reply.append(messageAction(retry ? 'Retry' : 'Continue', () => requestReply(chat, turn)));
        }
      }
      thread.append(user, reply);
    }
    if (nearBottom) scroll.scrollTop = scroll.scrollHeight;
  }

  function syncComposer() {
    const last = active.turns.at(-1);
    const blocked = active.readOnly || Boolean(active.conflict);
    const {sessionLost} = apiSession;
    sessionBanner.hidden = !sessionLost;
    input.disabled = blocked && !sessionLost;
    input.readOnly = sessionLost;
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight + 1, 150) + 'px';
    const hasDraft = Boolean(active.draft.trim());
    send.disabled = sessionLost || blocked || Boolean(last?.reconciling) || (!active.busy && !hasDraft);
    lookupButton.disabled = sessionLost || blocked || !lookupAvailable || active.busy || !hasDraft;
    send.classList.toggle('stop', active.busy);
    send.setAttribute('aria-label', active.busy ? 'Stop reply' : 'Send message');
    listRetry.disabled = sessionLost;
    detailRetry.hidden = !active.historyRetry;
    detailRetry.disabled = sessionLost || active.reloading;
    conflictPanel.hidden = !active.recovery;
    reloadChat.hidden = !active.conflict;
    reloadChat.disabled = sessionLost || active.reloading;
    copyText.hidden = !active.copyText;
    if (copyText.value !== (active.copyText || '')) copyText.value = active.copyText || '';
    const hideRecovery = !active.recovery || (Boolean(active.conflict) && !sessionLost);
    if (sessionLost && !hideRecovery && unsavedExchange.hidden) unsavedExchange.open = true;
    unsavedExchange.hidden = hideRecovery;
    unsavedPrompt.textContent = unsavedExchange.hidden ? '' : active.recovery.prompt;
    unsavedAnswer.textContent = unsavedExchange.hidden ? '' : active.recovery.answer;
    unsavedAnswer.hidden = !active.recovery?.answer;

    const replyStatus = last?.reconciling ? 'Checking whether this reply was saved…' :
      active.busy ? busyStatus(last?.compacting) : last?.error ||
        (last?.stopped ? 'Reply stopped.' : !last?.saved && last?.truncated ? 'Reply reached the token limit.' : '');
    const announcement = openedTitle ? 'Opened chat: ' + openedTitle : '';
    const mainStatus = active.reloading ? 'Loading saved chat…' : active.conflict || active.historyStatus;
    const message = [mainStatus || announcement, mainStatus || sessionLost ? '' : replyStatus, last?.saveUnconfirmed, active.copyStatus]
      .filter(Boolean).join(' ');
    if (status.textContent !== message) status.textContent = message;
  }

  function render() {
    renderSidebar();
    renderThread();
    syncComposer();
  }

  function appendSegment(turn, segment) {
    if (segment) turn.answer = turn.answer ? turn.answer + '\n' + segment : segment;
  }

  async function requestReply(chat, turn) {
    if (apiSession.sessionLost || turn.saved || chat.readOnly || chat.busy || chat.conflict) return;
    if (active === chat) openedTitle = '';
    chat.busy = true;
    const controller = new AbortController();
    chat.controller = controller;
    turn.stopped = false;
    turn.truncated = false;
    turn.error = '';
    turn.saveUnconfirmed = '';
    turn.stream = '';
    turn.compacting = false;
    if (!turn.answer) {
      delete turn.note;
      delete turn.sources;
      delete turn.withoutExcerpts;
    }
    render();
    scroll.scrollTop = scroll.scrollHeight;

    let checkSave = false;
    let conflicted = false;
    let streamStarted = false;
    try {
      const body = buildTurnRequest(chat, turn);
      checkSave = true;
      const response = await apiFetch('/api/chat', {
        method: 'POST',
        signal: controller.signal,
        headers: {'Content-Type': 'application/json'},
        body,
      });
      if (!response.ok) checkSave = false;
      if (!response.ok || !response.body) throw new Error('Could not connect to CsoulGPT. If you closed it, open it again from its window, then try again.');
      const reader = response.body.getReader();
      streamStarted = true;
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
            if (event.error) {
              checkSave = false;
              conflicted = event.conflict === true;
              throw new Error(event.error);
            }
            if (event.status === 'compacting') {
              turn.compacting = true;
              if (active === chat) syncComposer();
              continue;
            }
            if (event.done) {
              checkSave = false;
              const segment = turn.stream.trim();
              if (!segment) throw new Error('The model returned no answer. Try again.');
              appendSegment(turn, segment);
              turn.historyAnswer = turn.answer;
              turn.unsaved = '';
              turn.truncated = Boolean(event.truncated);
              if (typeof event.chat === 'string') chat.savedId = event.chat;
              if (typeof event.revision === 'string') chat.revision = event.revision;
              if (!apiSession.sessionLost) chat.recovery = null;
              chat.updated = new Date().toISOString();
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
      if (conflicted) Object.assign(chat, captureConflict(turn, chat.draft, chat.recovery, chat.turns.filter(item => typeof item.historyAnswer !== 'string')));
      if (checkSave && streamStarted && !controller.signal.aborted) await checkConnection();
      if (!apiSession.sessionLost && checkSave && savingEnabled && chat.savedId && turn.id) {
        turn.reconciling = true;
        if (active === chat) syncComposer();
        try {
          const saved = await fetchSavedChat(chat.savedId, AbortSignal.timeout(5000));
          const match = saved && matchingSavedTurn(saved, turn, chat.revision);
          if (match && !apiSession.sessionLost) {
            turn.answer = turn.historyAnswer = match.answer;
            turn.truncated = match.truncated;
            turn.unsaved = '';
            chat.revision = saved.revision;
            chat.updated = saved.updated;
            return;
          }
          if (saved && savedTurnIsBehind(saved, turn)) {
            // Saved, then another tab added more: this page cannot continue, so keep its text and offer Reload.
            Object.assign(chat, captureConflict(turn, chat.draft, chat.recovery, chat.turns.filter(item => typeof item.historyAnswer !== 'string')));
          } else if (!saved) turn.saveUnconfirmed = 'The save could not be confirmed.';
        } catch {
          turn.saveUnconfirmed = 'The save could not be confirmed.';
        } finally {
          turn.reconciling = false;
        }
      }
      if (controller.signal.aborted && !chat.conflict) {
        turn.stopped = true;
        const segment = turn.stream.trim();
        if (segment) {
          appendSegment(turn, segment);
          turn.unsaved = '';
        }
      } else {
        if (turn.stream.trim()) turn.unsaved = turn.stream.trim();
        turn.error = chat.conflict || (isConnectionError(error) ? 'Could not connect to CsoulGPT. If you closed it, open it again from its window, then try again.' : error.message);
      }
    } finally {
      turn.stream = '';
      turn.compacting = false;
      chat.controller = null;
      chat.busy = false;
      if (active === chat) {
        render();
        if (chat.conflict && !reloadChat.disabled) reloadChat.focus();
        else input.focus();
      } else renderSidebar();
    }
  }

  input.addEventListener('input', () => {
    active.draft = input.value;
    if (!active.turns.length && active.draft && !liveChats.has(active)) {
      liveChats.add(active);
      active.updated = new Date().toISOString();
      renderSidebar();
    } else if (!active.turns.length && !active.draft && liveChats.delete(active)) {
      renderSidebar();
    }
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
    if (prompt) sendTurn(prompt, lookup, true);
  }

  function sendTurn(prompt, lookup, consumesDraft = false) {
    if (apiSession.sessionLost || active.readOnly || active.busy || active.conflict) return;
    liveChats.add(active);
    active.updated = new Date().toISOString();
    const turn = {
      id: newTurnId(), prompt, answer: '', stream: '', truncated: false, stopped: false, error: '', lookup,
    };
    active.turns.push(turn);
    if (consumesDraft) active.draft = input.value = '';
    requestReply(active, turn);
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
    if (apiSession.sessionLost) return;
    const unavailable = 'Offline lookup is unavailable.';
    try {
      const response = await apiFetch('/api/knowledge');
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
  loadSavedChats();
  checkKnowledge();
}
