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

function isCurrentSavedSelection(token, currentToken, active, id) {
  return token === currentToken && active.readOnly === true && active.savedId === id;
}

function isSavedChatDetail(chat, id) {
  return chat?.source === 'browser' && chat.id === id &&
    typeof chat.revision === 'string' && chat.revision.length === 64 && /^[0-9a-f]+$/i.test(chat.revision);
}

if (typeof module !== 'undefined') {
  module.exports = {
    buildRequestBody, busyStatus, clipTitle, newChatId, HISTORY_CAP_BYTES, mergeChatRows,
    chatRowLabels, reconstructSavedTurns, isCurrentSavedSelection, isSavedChatDetail,
  };
} else startChat();

function startChat() {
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
  const detailRetry = document.querySelector('#detail-retry');
  const readOnlyReason = document.querySelector('#read-only-reason');
  const toggle = document.querySelector('.sidebar-toggle');

  const liveChats = new Set();
  let savedRows = [];
  let listLoading = false;
  let active = newChat();
  let selection = 0;
  let openedTitle = '';
  let lookupAvailable = false;

  function newChat() {
    return {
      turns: [], draft: '', busy: false, controller: null, savedId: newChatId(), revision: null,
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
    hideSidebar();
    render();
    if (title || chat.readOnly) {
      thread.focus({preventScroll: true});
      scroll.scrollTop = chat.readOnly ? 0 : scroll.scrollHeight;
    } else input.focus();
  }

  document.querySelector('.new').addEventListener('click', () => selectChat(newChat()));

  function renderSidebar() {
    const liveRows = [...liveChats].map(chat => ({
      id: chat.savedId, title: chat.turns.length ? clipTitle(chat.turns[0].prompt) : 'Draft chat',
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
    if (listLoading) return;
    listLoading = true;
    listStatus.textContent = 'Loading saved chats…';
    try {
      const response = await fetch('/api/chats');
      if (!response.ok) throw new Error();
      const {saving, chats, problem, skipped} = await response.json();
      if (typeof saving !== 'boolean' || !Array.isArray(chats)) throw new Error();
      savedRows = saving && !problem ? chats : [];
      if (!saving) listStatus.textContent = 'Saving is off, so earlier chats are not shown.';
      else if (problem === 'unreadable') listStatus.textContent = 'The saved chats folder could not be read. Check the folder and try again.';
      else listStatus.textContent = '';
      listRetry.hidden = !saving || problem !== 'unreadable';
      listSkipped.textContent = saving && skipped > 0 ? `${skipped} saved files could not be read.` : '';
      renderSidebar();
    } catch {
      listStatus.textContent = 'Saved chats could not be loaded. Try again.';
      listRetry.hidden = false;
    } finally {
      listLoading = false;
    }
  }

  async function openSavedChat(row) {
    const chat = {
      savedId: row.id, turns: [], draft: '', busy: false, readOnly: true, historyStatus: 'Loading saved chat…',
    };
    selectChat(chat);
    const token = selection;
    const isCurrent = () => isCurrentSavedSelection(token, selection, active, row.id);
    try {
      const response = await fetch('/api/chats/' + encodeURIComponent(row.id));
      if (!isCurrent()) return;
      if (response.status === 404) {
        chat.historyStatus = 'This saved chat is no longer available.';
      } else {
        if (!response.ok) throw new Error();
        const saved = await response.json();
        if (!isCurrent()) return;
        if (!isSavedChatDetail(saved, row.id)) throw new Error();
        chat.turns = reconstructSavedTurns(saved.messages);
        chat.revision = saved.revision;
        chat.language = saved.language;
        chat.historyStatus = 'Opened chat: ' + (row.title || 'Untitled chat');
      }
    } catch {
      if (!isCurrent()) return;
      chat.historyStatus = 'This saved chat could not be read. Try again.';
      chat.historyRetry = () => openSavedChat(row);
    }
    renderThread();
    scroll.scrollTop = 0;
    syncComposer();
  }

  listRetry.addEventListener('click', loadSavedChats);
  detailRetry.addEventListener('click', () => active.historyRetry?.());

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
      if (chat.readOnly) {
        if (chat.language) reply.lang = chat.language;
      } else reply.lang = 'en';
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
        if (chat.readOnly && turn.truncated) {
          const note = document.createElement('p');
          note.className = 'reply-note';
          note.textContent = 'Reply reached the token limit.';
          reply.append(note);
        }
        if (!chat.readOnly && !chat.conflict && turn === last && (turn.truncated || turn.stopped || turn.error)) {
          const retry = turn.error || !turn.answer;
          reply.append(messageAction(retry ? 'Retry' : 'Continue', () => requestReply(chat, turn)));
        }
      }
      thread.append(user, reply);
    }
    if (nearBottom) scroll.scrollTop = scroll.scrollHeight;
  }

  function syncComposer() {
    const readOnly = active.readOnly === true;
    input.disabled = readOnly;
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight + 1, 150) + 'px';
    const hasDraft = Boolean(active.draft.trim());
    send.disabled = readOnly || (!active.busy && (!hasDraft || active.conflict));
    lookupButton.disabled = readOnly || !lookupAvailable || active.busy || !hasDraft || active.conflict;
    send.classList.toggle('stop', active.busy);
    send.setAttribute('aria-label', active.busy ? 'Stop reply' : 'Send message');
    detailRetry.hidden = !active.historyRetry;
    readOnlyReason.hidden = !(readOnly && active.revision);

    const last = active.turns.at(-1);
    const replyStatus = active.busy ? busyStatus(last?.compacting) : last?.error ||
      (last?.stopped ? 'Reply stopped.' : last?.truncated ? 'Reply reached the token limit.' : '');
    const announcement = openedTitle ? 'Opened chat: ' + openedTitle : '';
    const message = readOnly ? active.historyStatus : [announcement, replyStatus].filter(Boolean).join(' ');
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
    if (chat.readOnly || chat.busy || chat.conflict) return;
    if (active === chat) openedTitle = '';
    chat.busy = true;
    const controller = new AbortController();
    chat.controller = controller;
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
      .filter(item => item.historyAnswer)
      .flatMap(item => [
        {role: 'user', content: item.prompt},
        {role: 'assistant', content: item.historyAnswer},
      ]);
    try {
      // A reply that was retried without excerpts continues without them too.
      const lookup = turn.lookup && !(turn.answer && turn.withoutExcerpts);
      const body = buildRequestBody({
        prompt: turn.prompt, history, partial: turn.answer || null, lookup, chat: chat.savedId,
        turnId: turn.id, wasLookup: Boolean(turn.lookup), revision: chat.revision,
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
            if (event.error) {
              chat.conflict = event.conflict === true;
              throw new Error(event.error);
            }
            if (event.status === 'compacting') {
              turn.compacting = true;
              if (active === chat) syncComposer();
              continue;
            }
            if (event.done) {
              const segment = turn.stream.trim();
              if (!segment) throw new Error('The model returned no answer. Try again.');
              appendSegment(turn, segment);
              turn.historyAnswer = turn.answer;
              turn.unsaved = '';
              turn.truncated = Boolean(event.truncated);
              if (typeof event.chat === 'string') chat.savedId = event.chat;
              if (typeof event.revision === 'string') chat.revision = event.revision;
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
      if (controller.signal.aborted) {
        turn.stopped = true;
        const segment = turn.stream.trim();
        if (segment) {
          appendSegment(turn, segment);
          turn.unsaved = '';
        }
      } else {
        if (turn.stream.trim()) turn.unsaved = turn.stream.trim();
        turn.error = error.message === 'Failed to fetch' ? 'Could not connect to CsoulGPT. Try again.' : error.message;
      }
    } finally {
      turn.stream = '';
      turn.compacting = false;
      chat.controller = null;
      chat.busy = false;
      if (active === chat) {
        render();
        input.focus();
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
    if (!prompt || active.readOnly || active.busy || active.conflict) return;
    liveChats.add(active);
    active.updated = new Date().toISOString();
    const turn = {
      id: newTurnId(), prompt, answer: '', stream: '', truncated: false, stopped: false, error: '', lookup,
    };
    active.turns.push(turn);
    active.draft = input.value = '';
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
  loadSavedChats();
  checkKnowledge();
}
