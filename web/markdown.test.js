'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {parseReply} = require('./markdown.js');
const {buildRequestBody, busyStatus, clipTitle, newChatId, HISTORY_CAP_BYTES} = require('./chat.js');
const {chatRowLabels, mergeChatRows, reconstructSavedTurns, isCurrentSavedSelection, isSavedChatDetail} = require('./chat.js');
const {buildTurnRequest, isSavedCutoff, captureConflict, restoreSavedChat, matchingSavedTurn, savedTurnIsBehind} = require('./chat.js');
const {sessionKeyFromHash, readSessionKey, createApiSession} = require('./chat.js');

const sessionKey = 'abcdefghijklmnopqrstuvwxyz_0123456789-ABCDE';

test('extracts only a valid session key from a launch hash', () => {
  assert.equal(sessionKeyFromHash(`#key=${sessionKey}`), sessionKey);
  for (const hash of ['', '#tab=chat', '#key=', '#key=short', '#key=' + 'a'.repeat(101),
    `#key=${sessionKey}%0A`, `#key=${sessionKey}%2B`, `#key=${sessionKey}&key=${sessionKey}`]) {
    assert.equal(sessionKeyFromHash(hash), null, hash);
  }
});

test('scrubs the launch hash before storage and reuses the key on refresh', () => {
  const location = {hash: `#key=${sessionKey}`, pathname: '/', search: '?tab=chat'};
  const storage = new Map();
  const history = {
    replaceState(state, title, url) {
      assert.deepEqual([state, title, url], [null, '', '/?tab=chat']);
      location.hash = '';
    },
  };
  const getStorage = () => {
    assert.equal(location.hash, '');
    return {getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value)};
  };
  assert.equal(readSessionKey(location, history, getStorage), sessionKey);
  assert.equal(readSessionKey(location, history, getStorage), sessionKey);
});

test('keeps the launch key for this load when session storage is blocked', () => {
  const location = {hash: `#key=${sessionKey}`, pathname: '/', search: ''};
  const history = {replaceState() { location.hash = ''; }};
  const getStorage = () => { throw new Error('Storage blocked'); };
  assert.equal(readSessionKey(location, history, getStorage), sessionKey);
  assert.equal(location.hash, '');
  assert.equal(readSessionKey(location, history, getStorage), null);
});

test('sends the session key with GETs and preserves caller headers and signal', async () => {
  const signal = new AbortController().signal;
  const headers = new Headers({'Accept': 'application/json', 'x-csoulgpt-key': 'old-key'});
  const {apiFetch} = createApiSession(sessionKey, async (path, options) => {
    assert.equal(path, '/api/chats');
    assert.equal(options.headers.get('X-CsoulGPT-Key'), sessionKey);
    assert.equal(options.headers.get('Accept'), 'application/json');
    assert.equal(options.signal, signal);
    assert.equal(options.redirect, 'error');
    assert.equal(options.cache, 'no-store');
    return new Response('{}');
  });
  await apiFetch('/api/chats', {headers, signal, redirect: 'follow', cache: 'force-cache'});
  assert.equal(headers.get('X-CsoulGPT-Key'), 'old-key');
});

test('starts expired without a key and sends no request', async () => {
  const api = createApiSession(null, () => assert.fail('No request should be sent'));
  assert.equal(api.sessionLost, true);
  await assert.rejects(api.apiFetch('/api/chats'));
});

test('expires on 403 and stays expired when a pending request succeeds', async () => {
  let finishList;
  const loss = [];
  const api = createApiSession(sessionKey, path => path === '/api/chats'
    ? new Promise(resolve => { finishList = resolve; })
    : Promise.resolve(new Response(null, {status: 403})), () => loss.push(api.sessionLost));
  const pendingList = api.apiFetch('/api/chats');
  const forbidden = await api.apiFetch('/api/knowledge');
  assert.equal(forbidden.status, 403);
  assert.equal(api.sessionLost, true);
  finishList(new Response('{}'));
  assert.equal((await pendingList).ok, true);
  assert.equal(api.sessionLost, true);
  assert.deepEqual(loss, [true]);
});

test('a refused connection checks the server but never expires the page by itself', async () => {
  const paths = [];
  const api = createApiSession(sessionKey, async path => {
    paths.push(path);
    if (path !== '/api/chats') throw new TypeError('Failed to fetch');
    return new Response('{}');
  });
  await api.apiFetch('/api/chats');
  await assert.rejects(api.apiFetch('/api/chat', {method: 'POST'}), /Failed to fetch/);
  assert.deepEqual(paths, ['/api/chats', '/api/chat', '/api/knowledge']);
  assert.equal(api.sessionLost, false);
  assert.equal((await api.apiFetch('/api/chats')).ok, true);  // usable again once the server answers
});

test('a healthy follow-up after an interrupted stream keeps the session usable', async () => {
  const paths = [];
  const api = createApiSession(sessionKey, async path => {
    paths.push(path);
    if (path === '/api/chat') {
      return new Response(new ReadableStream({start(controller) {
        controller.error(new TypeError('network error'));
      }}));
    }
    return new Response('{}');
  });
  const reply = await api.apiFetch('/api/chat', {method: 'POST'});
  await assert.rejects(reply.text(), /network error/);
  assert.equal(api.sessionLost, false);
  await api.checkConnection();
  assert.deepEqual(paths, ['/api/chat', '/api/knowledge']);
  assert.equal(api.sessionLost, false);
});

test('treats the two-tab busy reply as a chat error with a usable session', async () => {
  const busy = 'CsoulGPT is already answering in two other tabs. Wait for one to finish, then try again.';
  const paths = [];
  const api = createApiSession(sessionKey, async path => {
    paths.push(path);
    return new Response(JSON.stringify({error: busy}) + '\n');
  });
  const reply = await api.apiFetch('/api/chat', {method: 'POST'});
  assert.deepEqual(JSON.parse(await reply.text()), {error: busy});
  assert.deepEqual(paths, ['/api/chat']);
  assert.equal(api.sessionLost, false);
});

const text = text => ({type: 'text', text});
const code = text => ({type: 'code', text});
const strong = (...children) => ({type: 'strong', children});
const em = (...children) => ({type: 'em', children});
const link = (href, ...children) => ({type: 'link', href, children});
const table = (align, header, rows = []) => ({type: 'table', align, header, rows});
const paragraph = (...inline) => ({type: 'paragraph', inline});
const heading = (level, value) => ({type: 'heading', level, inline: [text(value)]});
const item = (value, ...children) => ({inline: [text(value)], children});
const list = (ordered, start, ...items) => ({type: 'list', ordered, start, items});

test('parses all six ATX heading levels', () => {
  for (let level = 1; level <= 6; level++) {
    assert.deepEqual(parseReply(`${'#'.repeat(level)} Heading`), [heading(level, 'Heading')]);
  }
});

test('keeps the nested shopping list under its heading and parent item', () => {
  assert.deepEqual(parseReply('# Shopping List\n\n## Fruit\n- Apples\n- Bananas\n  - Red\n  - Yellow\n\n## Snacks\n- Chips'), [
    heading(1, 'Shopping List'),
    heading(2, 'Fruit'),
    list(false, 1, item('Apples'), item('Bananas', list(false, 1, item('Red'), item('Yellow')))),
    heading(2, 'Snacks'),
    list(false, 1, item('Chips')),
  ]);
});

test('recognizes the four bullet markers and tab nesting', () => {
  assert.deepEqual(parseReply('- Bananas\n  - Red\n  - Yellow'), [
    list(false, 1, item('Bananas', list(false, 1, item('Red'), item('Yellow')))),
  ]);
  assert.deepEqual(parseReply('- First\n\t+ Nested\n* Next\n+ item\n• item'), [
    list(false, 1, item('First', list(false, 1, item('Nested'))), item('Next'), item('item'), item('item')),
  ]);
});

test('keeps an indented fence inside the ordered item and strips its indentation', () => {
  assert.deepEqual(parseReply('1. Run this:\n   ```bash\n   npm install\n   ```\n2. Then go'), [
    list(true, 1, item('Run this:', {type: 'code', text: 'npm install', lang: 'bash'}), item('Then go')),
  ]);
});

test('continues an ordered item and joins list items across blank lines', () => {
  assert.deepEqual(parseReply('3) First line\n   continuation\n\n4) Second line'), [
    list(true, 3, item('First line\ncontinuation'), item('Second line')),
  ]);
});

test('keeps indented code and literal list markers inside an unclosed fence', () => {
  assert.deepEqual(parseReply('```\n  first\n- literal'), [
    {type: 'code', text: '  first\n- literal', lang: ''},
  ]);
});

test('distinguishes horizontal rules from bold prose and list items', () => {
  assert.deepEqual(parseReply('---\n***\n___\n**bold**\n* item'), [
    {type: 'hr'}, {type: 'hr'}, {type: 'hr'}, paragraph(strong(text('bold'))), list(false, 1, item('item')),
  ]);
});

test('parses quote contents as blocks', () => {
  assert.deepEqual(parseReply('> quote\n> - item'), [
    {type: 'quote', blocks: [paragraph(text('quote')), list(false, 1, item('item'))]},
  ]);
});

test('nests emphasis and inline code inside strong and emphasis', () => {
  assert.deepEqual(parseReply('*italic* and _italic_\n***wow***\n**bold with `code`**\n*em with `code`*\n**bold *and em***'), [
    paragraph(em(text('italic')), text(' and '), em(text('italic')), text('\n'),
      strong(em(text('wow'))), text('\n'), strong(text('bold with '), code('code')), text('\n'),
      em(text('em with '), code('code')), text('\n'), strong(text('bold '), em(text('and em')))),
  ]);
});

test('leaves ordinary asterisks, intraword underscores, and escaped stars literal', () => {
  assert.deepEqual(parseReply('5 * 3 = 15, 5 * 3 * 2, snake_case and snake_case_again, \\*literal\\*'), [
    paragraph(text('5 * 3 = 15, 5 * 3 * 2, snake_case and snake_case_again, *literal*')),
  ]);
});

test('leaves literal HTML and its attribute URLs as text', () => {
  const value = '<b title="https://example.org">HTML</b>';
  assert.deepEqual(parseReply(value), [paragraph(text(value))]);
});

test('parses aligned tables with inline formatting and ragged rows', () => {
  assert.deepEqual(parseReply('A | B | C | D\n:--- | :---: | ---: | ---\n| **a *b* `c`** | [d](https://x.org) |\n| e | f | g | h | [drop](https://x.org) |'), [
    table(['left', 'center', 'right', null], [[text('A')], [text('B')], [text('C')], [text('D')]], [
      [[strong(text('a '), em(text('b')), text(' '), code('c'))], [link('https://x.org/', text('d'))], [], []],
      [[text('e')], [text('f')], [text('g')], [text('h')]],
    ]),
  ]);
});

test('allows header-only and one-column tables to interrupt paragraphs', () => {
  assert.deepEqual(parseReply('Here it is:\r\n| A |\r\n|---|\r\n| first |\r\nAfter\r\n\r\n| B |\r\n|---|'), [
    paragraph(text('Here it is:')), table([null], [[text('A')]], [[[text('first')]]]),
    paragraph(text('After')), table([null], [[text('B')]]),
  ]);
  assert.deepEqual(parseReply('| A |\n|---|\n\n| B |\n|---|'), [
    table([null], [[text('A')]]), table([null], [[text('B')]]),
  ]);
});

test('recognizes tables in quotes and on indented, same-line, or post-list starts', () => {
  const expected = table([null, null], [[text('A')], [text('B')]], [[[text('a')], [text('b')]]]);
  assert.deepEqual(parseReply('> | A | B |\n> |---|---|\n> |a|b|'), [{type: 'quote', blocks: [expected]}]);
  assert.deepEqual(parseReply('- item\n  | A | B |\n  |---|---|\n  |a|b|'), [list(false, 1, item('item', expected))]);
  assert.deepEqual(parseReply('- | A | B |\n  |---|---|\n  |a|b|'), [list(false, 1, {inline: [], children: [expected]})]);
  assert.deepEqual(parseReply('- item\n| A | B |\n|---|---|\n|a|b|'), [list(false, 1, item('item')), expected]);
});

test('requires a complete matching delimiter and gives existing block markers precedence', () => {
  assert.deepEqual(parseReply('| A | B |\n|---|'), [paragraph(text('| A | B |\n|---|'))]);
  assert.deepEqual(parseReply('| A |\n---'), [paragraph(text('| A |')), {type: 'hr'}]);
  assert.deepEqual(parseReply('| A |\n|---|\n# heading |'), [table([null], [[text('A')]]), heading(1, 'heading |')]);
  assert.deepEqual(parseReply('| A | B |\n|---|:'), [paragraph(text('| A | B |\n|---|:'))]);
});

test('splits table cells at structural pipes and decodes escaped pipes once', () => {
  const source = '| ``a`|b`` | `unmatched | a\\|b | c\\\\| d\\\\\\|e |\n|---|---|---|---|---|';
  assert.deepEqual(parseReply(source), [table([null, null, null, null, null], [
    [code('a`|b')], [text('`unmatched')], [text('a|b')], [text('c\\')], [text('d\\|e')],
  ])]);
  assert.deepEqual(parseReply('| `a\\|b` |\n|---|'), [table([null], [[code('a|b')]])]);
});

test('bounds table cells and columns and preserves excess material', () => {
  const column = '| A |\n|---|\n' + '| a |\n'.repeat(20000);
  const blocks = parseReply(column);
  assert.equal(blocks[0].rows.length, 19999);
  assert.deepEqual(blocks[1], paragraph(text('| a |')));
  const wide = 'A|'.repeat(1000) + 'A\n' + '---|'.repeat(1000) + '---';
  assert.deepEqual(parseReply(wide), [paragraph(text(wide))]);
});

test('normalizes links with angle destinations, titles, IDNs and balanced parentheses', () => {
  assert.deepEqual(parseReply('[a](hTtP://Example.org) [b](HTTPS://x.org/p "title") [c](<https://例子.测试>) [d](https://x.org/Python_(language)).'), [
    paragraph(link('http://example.org/', text('a')), text(' '), link('https://x.org/p', text('b')), text(' '),
      link('https://xn--fsqu00a.xn--0zwm56d/', text('c')), text(' '), link('https://x.org/Python_(language)', text('d')), text('.')),
  ]);
});

test('consumes every rejected link or image as one literal token', () => {
  for (const url of ['javascript:alert(1)', 'JaVaScRiPt:alert(1)', 'data:text/html,x', 'file:///x', 'mailto:a@x.org',
    '/relative', 'https://user:pass@x.org', 'https://@x.org', 'HTTPS://user@x.org/a', 'https://x.org\\@other.org', 'ht\ttps://x.org', 'htt\nps://x.org',
    'https://', 'https:///path', 'https://x.org/' + 'a'.repeat(2048), 'https://x.org/((nested))', 'https://x.org/a b']) {
    for (const label of ['[https://example.org]', '![**alt**]']) {
      const source = `${label}(${url})`;
      assert.deepEqual(parseReply(source), [paragraph(text(source))]);
    }
  }
});

test('renders images as link text and suppresses link forms in formatted link labels', () => {
  assert.deepEqual(parseReply('![a](https://x.org) ![](https://x.org) [**see [other](https://a.org) ![alt](https://b.org) <https://c.org> https://d.org `code`**](https://x.org)'), [
    paragraph(link('https://x.org/', text('Image: a')), text(' '), link('https://x.org/', text('Image: https://x.org/')), text(' '),
      link('https://x.org/', strong(text('see [other](https://a.org) ![alt](https://b.org) <https://c.org> https://d.org '), code('code')))),
  ]);
  assert.deepEqual(parseReply('\\[literal](https://x.org)'), [paragraph(text('[literal]('), link('https://x.org/', text('https://x.org')), text(')'))]);
});

test('autolinks HTTP URLs while preserving punctuation, emphasis, code and Unicode text', () => {
  assert.deepEqual(parseReply('<https://x.org> https://x.org/path.,:;!?\'" https://x.org/Python_(language)). https://x.org/路径。后 abchttps://x.org www.x.org `https://x.org` **https://example.org/a_b** https://x.org/file_'), [
    paragraph(link('https://x.org/', text('https://x.org')), text(' '), link('https://x.org/path', text('https://x.org/path')), text('.,:;!?\'" '),
      link('https://x.org/Python_(language)', text('https://x.org/Python_(language)')), text('). '),
      link('https://x.org/%E8%B7%AF%E5%BE%84', text('https://x.org/路径')), text('。后 abchttps://x.org www.x.org '), code('https://x.org'), text(' '),
      strong(link('https://example.org/a_b', text('https://example.org/a_b'))), text(' '), link('https://x.org/file_', text('https://x.org/file_'))),
  ]);
});

test('autolinks a URL written directly after Chinese, Japanese or Korean text', () => {
  assert.deepEqual(parseReply('网址是https://example.com。谢谢 サイトhttps://a.jp 주소https://b.kr cafébhttps://c.fr'), [
    paragraph(text('网址是'), link('https://example.com/', text('https://example.com')), text('。谢谢 サイト'),
      link('https://a.jp/', text('https://a.jp')), text(' 주소'), link('https://b.kr/', text('https://b.kr')),
      text(' cafébhttps://c.fr')),
  ]);
});

test('keeps rejected angle destinations atomic, including across lines', () => {
  const source = '<https://x.org/\npath> <https://user:pass@x.org/> <https://@x.org/> <https://x.org/\u0001x>';
  assert.deepEqual(parseReply(source), [paragraph(text(source))]);
  assert.deepEqual(parseReply('See https://@x.org and https://x.org/a@b.'), [
    paragraph(text('See https://@x.org and '), link('https://x.org/a@b', text('https://x.org/a@b')), text('.')),
  ]);
});

test('keeps an unfinished link visible when a reply stops', () => {
  assert.deepEqual(parseReply('[Python](https://www.pyth'), [
    paragraph(text('[Python]('), link('https://www.pyth/', text('https://www.pyth'))),
  ]);
});

test('keeps megabyte-scale malformed sources in one paragraph', () => {
  for (const pattern of ['[', '](', '|', '`|', '\\|', 'http://', 'https://a.b/(((', '![', '<https://', '[a](https://x.org/']) {
    const source = pattern.repeat(Math.ceil(1000000 / pattern.length));
    const blocks = parseReply(source);
    assert.equal(blocks.length, 1, pattern);
    assert.equal(blocks[0].type, 'paragraph', pattern);
    if (pattern === '[') assert.deepEqual(blocks, [paragraph(text(source))]);
  }
});

const exchange = value => [{role: 'user', content: value}, {role: 'assistant', content: 'answer'}];

test('keeps normal request JSON identical with lookup omitted or false', () => {
  const request = {prompt: 'current', history: exchange('earlier'), partial: null};
  const expected = '{"prompt":"current","history":[{"role":"user","content":"earlier"},{"role":"assistant","content":"answer"}],"partial":null}';
  assert.equal(buildRequestBody(request), expected);
  assert.equal(buildRequestBody({...request, lookup: false}), expected);
});

test('includes lookup on initial and continued lookup requests', () => {
  for (const partial of [null, 'start of reply']) {
    const request = {prompt: 'current', history: exchange('earlier'), partial, lookup: true};
    assert.deepEqual(JSON.parse(buildRequestBody(request)), request);
  }
});

test('includes the saved chat id only when there is one', () => {
  const request = {prompt: 'current', history: [], partial: null};
  assert.equal(JSON.parse(buildRequestBody(request)).chat, undefined);
  assert.equal(JSON.parse(buildRequestBody({...request, chat: null})).chat, undefined);
  assert.equal(JSON.parse(buildRequestBody({...request, chat: '20261213-101500-abc123'})).chat, '20261213-101500-abc123');
  assert.equal(JSON.parse(buildRequestBody({...request, chat: '20261213-101500-abc123'})).revision, null);
  const revision = 'a'.repeat(64);
  assert.equal(JSON.parse(buildRequestBody({...request, chat: '20261213-101500-abc123', revision})).revision, revision);
});

test('makes saved chat ids in the server\'s format', () => {
  assert.match(newChatId(new Date('2026-12-13T04:05:06.789Z')), /^20261213-040506-[0-9a-f]{6}$/);
  assert.notEqual(newChatId(), newChatId());
});

test('marks a lookup continued without excerpts so it is saved as a lookup', () => {
  const request = {prompt: 'current', history: [], partial: 'start'};
  assert.equal(JSON.parse(buildRequestBody({...request, lookup: false, wasLookup: true})).was_lookup, true);
  assert.equal(JSON.parse(buildRequestBody({...request, lookup: true, wasLookup: true})).was_lookup, undefined);
  assert.equal(JSON.parse(buildRequestBody({...request, wasLookup: false})).was_lookup, undefined);
});

test('includes the turn id only when there is one', () => {
  const request = {prompt: 'current', history: [], partial: null};
  assert.equal(JSON.parse(buildRequestBody(request)).turn, undefined);
  assert.equal(JSON.parse(buildRequestBody({...request, turnId: 'abc-123'})).turn, 'abc-123');
});

test('drops the oldest whole exchange using serialized UTF-8 bytes', () => {
  const latest = exchange('😀'.repeat(60000));
  const older = exchange('😀'.repeat(180000));
  const request = {prompt: 'current', history: [...older, ...latest], partial: 'keep me'};
  const body = buildRequestBody(request);
  assert.deepEqual(JSON.parse(body), {...request, history: latest, history_offset: 2});
  assert.equal(request.history.length, 4);
  assert.ok(new TextEncoder().encode(body).length <= 1024 * 1024);
});

test('caps history at 900 KB', () => {
  assert.equal(HISTORY_CAP_BYTES, 900 * 1024);
  const small = exchange('x'.repeat(100000));
  const history = Array.from({length: 12}, () => small).flat();  // ~1.2 MB in all
  const body = buildRequestBody({prompt: 'p', history, partial: null});
  const sent = JSON.parse(body);
  assert.ok(sent.history.length < history.length);
  assert.ok(sent.history.length > 16);  // more than the old 256 KB cap would keep
  assert.ok(new TextEncoder().encode(body).length <= HISTORY_CAP_BYTES);
});

test('omits history_offset when nothing is dropped', () => {
  const request = {prompt: 'current', history: exchange('earlier'), partial: null};
  assert.equal(Object.hasOwn(JSON.parse(buildRequestBody(request)), 'history_offset'), false);
  assert.equal(buildRequestBody({...request, history: []}).includes('history_offset'), false);
});

test('history_offset counts the messages left out, always even', () => {
  const history = Array.from({length: 12}, (_, i) => exchange(`${i}`.padEnd(100000, 'x'))).flat();
  const sent = JSON.parse(buildRequestBody({prompt: 'p', history, partial: null}));
  assert.equal(sent.history_offset % 2, 0);
  assert.ok(sent.history_offset > 0);
  assert.equal(sent.history_offset + sent.history.length, history.length);
  assert.deepEqual(sent.history, history.slice(sent.history_offset));
});

test('history_offset covers all of the history when only the prompt fits', () => {
  const request = {prompt: 'x'.repeat(950000), history: exchange('old'), partial: 'keep me'};
  assert.deepEqual(JSON.parse(buildRequestBody(request)), {...request, history: [], history_offset: 2});
});

test('shows the summarizing status only while compacting', () => {
  assert.equal(busyStatus(true), 'Summarizing earlier messages…');
  assert.equal(busyStatus(false), 'CsoulGPT is replying…');
  assert.equal(busyStatus(undefined), 'CsoulGPT is replying…');
});

test('throws the local message when serialized prompt and partial exceed 1 MB', () => {
  const request = {prompt: '😀'.repeat(249999), history: exchange('old'), partial: 'keep me'};
  assert.throws(() => buildRequestBody(request), {message: 'That message is too long. Shorten it and try again.'});
});

test('clips the sidebar title by whole graphemes and falls back to whole code points', () => {
  const prefix = 'x'.repeat(45);
  assert.equal(clipTitle(`${prefix}👩‍💻 suffix`), `${prefix}👩‍💻`);
  assert.equal(clipTitle(`${prefix}😀 suffix`, null), `${prefix}😀`);
  assert.equal(clipTitle('line\n with   spaces'), 'line with spaces');
});

test('keeps very deep nesting as plain text instead of exhausting the stack', () => {
  let block = parseReply('> '.repeat(10000) + 'deep')[0];
  let depth = 0;
  while (block.type === 'quote') {
    block = block.blocks[0];
    depth++;
  }
  assert.equal(depth, 25);
  assert.equal(block.type, 'paragraph');
  assert.ok(block.inline[0].text.endsWith('deep'));
  const list = Array.from({length: 3000}, (_, level) => ' '.repeat(level * 2) + '- item').join('\n');
  assert.doesNotThrow(() => parseReply(list));
});

const savedRow = (id, updated, source = 'browser', title = 'Same title') => ({id, title, updated, source});

test('lists only browser chats, newest first with descending id for ties', () => {
  const older = savedRow('20261215-090000-aaaaaa', '2026-12-15T09:00:00Z');
  const sameTime = savedRow('20261216-090000-bbbbbb', '2026-12-16T09:00:00Z');
  const newerId = savedRow('20261216-090000-cccccc', '2026-12-16T09:00:00Z');
  const terminal = savedRow('20261217-090000-dddddd', '2026-12-17T09:00:00Z', 'terminal');
  assert.deepEqual(mergeChatRows([older, sameTime, terminal, newerId], []), [newerId, sameTime, older]);
});

test('distinguishes matching titles by displayed date and then id suffix', () => {
  const rows = [
    savedRow('20261215-090000-aaaaaa', '2026-12-15T09:00:00Z'),
    savedRow('20261216-090000-bbbbbb', '2026-12-16T09:00:00Z'),
    savedRow('20261216-090000-cccccc', '2026-12-16T09:00:00.500Z'),
    savedRow('20261217-090000-dddddd', '2026-12-17T09:00:00Z', 'browser', 'Unique'),
  ];
  const formatTime = new Intl.DateTimeFormat('en-GB', {
    dateStyle: 'short', timeStyle: 'medium', timeZone: 'UTC',
  });
  assert.deepEqual([...chatRowLabels(rows, stamp => formatTime.format(new Date(stamp))).values()], [
    'Same title · 15/12/2026, 09:00:00',
    'Same title · 16/12/2026, 09:00:00 · bbbbbb',
    'Same title · 16/12/2026, 09:00:00 · cccccc',
    'Unique',
  ]);
});

test('uses the full ids when matching titles also share a time and suffix', () => {
  const updated = '2026-12-16T09:00:00Z';
  const earlier = savedRow('20261215-090000-aaaaaa', updated);
  const later = savedRow('20261216-090000-aaaaaa', updated);
  const labels = chatRowLabels([earlier, later], () => '16/12/2026, 09:00:00');
  assert.equal(labels.get(earlier.id), 'Same title · 16/12/2026, 09:00:00 · 20261215-090000-aaaaaa');
  assert.equal(labels.get(later.id), 'Same title · 16/12/2026, 09:00:00 · 20261216-090000-aaaaaa');
});

test('reconstructs saved pairs with only recorded turn metadata', () => {
  const messages = [
    {role: 'user', content: 'Pista', turn: 'turn-1', lookup: true},
    {role: 'assistant', content: 'Todavía', truncated: true},
    {role: 'user', content: '继续'},
    {role: 'assistant', content: '好的'},
  ];
  assert.deepEqual(reconstructSavedTurns(messages), [
    {id: 'turn-1', prompt: 'Pista', answer: 'Todavía', historyAnswer: 'Todavía', truncated: true, lookup: true, saved: true},
    {id: undefined, prompt: '继续', answer: '好的', historyAnswer: '好的', truncated: false, lookup: false, saved: true},
  ]);
});

test('keeps markup literal in saved titles, prompts and parsed answers', () => {
  const markup = '<img src=x onerror=alert(1)>';
  const row = savedRow('20261217-090000-aaaaaa', '2026-12-17T09:00:00Z', 'browser', markup);
  const [turn] = reconstructSavedTurns([{role: 'user', content: markup}, {role: 'assistant', content: markup}]);
  assert.equal(chatRowLabels([row]).get(row.id), markup);
  assert.equal(turn.prompt, markup);
  assert.equal(turn.answer, markup);
  assert.deepEqual(parseReply(turn.answer), [paragraph(text(markup))]);
});

test('merges a late list without replacing or dropping live chats', () => {
  const overlap = savedRow('20261216-090000-bbbbbb', '2026-12-16T09:00:00Z');
  const historical = savedRow('20261215-090000-aaaaaa', '2026-12-15T09:00:00Z');
  const live = {...overlap, updated: '2026-12-17T09:00:00Z', chat: {draft: 'Keep this', busy: true}};
  const draftOnly = {id: '20261216-120000-cccccc', updated: '2026-12-16T12:00:00Z', chat: {draft: 'Unsent'}};
  const rows = mergeChatRows([overlap, historical], [live, draftOnly]);
  assert.deepEqual(rows, [live, draftOnly, historical]);
  assert.strictEqual(rows[0].chat, live.chat);
});

test('drops a pending open or reload after selecting another chat or reselecting', () => {
  const saved = {savedId: 'saved'};
  assert.equal(isCurrentSavedSelection(3, 3, saved, saved), true);
  assert.equal(isCurrentSavedSelection(3, 3, {...saved}, saved), false);
  assert.equal(isCurrentSavedSelection(3, 5, saved, saved), false);
});

test('validates saved detail identity, source and exact revision', () => {
  const detail = {id: 'saved', source: 'browser', revision: 'aB12'.repeat(16)};
  assert.equal(isSavedChatDetail(detail, 'saved'), true);
  assert.equal(isSavedChatDetail(detail, 'other'), false);
  for (const invalid of [
    {...detail, source: 'terminal'}, {...detail, revision: 'z'.repeat(64)},
    {...detail, revision: detail.revision + '\n'}, {...detail, revision: 'a'.repeat(63) + '\n'},
    {...detail, revision: 0}, null,
  ]) assert.equal(isSavedChatDetail(invalid, 'saved'), false);
});

test('builds a resumed append with its revision and the capped saved history', () => {
  const saved = {
    revision: 'a'.repeat(64),
    messages: [...exchange('😀'.repeat(235000)), ...exchange('latest')],
  };
  const turn = {id: 'fresh-id', prompt: 'Continue your previous answer.', answer: ''};
  const chat = {...restoreSavedChat(saved), savedId: 'saved', turns: [...reconstructSavedTurns(saved.messages), turn]};
  assert.deepEqual(JSON.parse(buildTurnRequest(chat, turn)), {
    prompt: turn.prompt, history: exchange('latest'), history_offset: 2, partial: null,
    chat: 'saved', revision: saved.revision, turn: 'fresh-id',
  });
});

test('includes even a blank saved reply and excludes unacknowledged turns from history', () => {
  const blank = [{role: 'user', content: 'old'}, {role: 'assistant', content: ''}];
  const turn = {id: 'fresh-id', prompt: 'next'};
  const chat = {turns: [...reconstructSavedTurns(blank), {prompt: 'interrupted', answer: 'unsaved'}, turn]};
  assert.deepEqual(JSON.parse(buildTurnRequest(chat, turn)).history, blank);
});

test('offers a finish follow-up only for the last saved cut-off reply', () => {
  const cutOff = {saved: true, truncated: true};
  assert.equal(isSavedCutoff(cutOff, cutOff), true);
  assert.equal(isSavedCutoff(cutOff, {...cutOff}), false);
  for (const turn of [{saved: true, truncated: false}, {truncated: true}]) {
    assert.equal(isSavedCutoff(turn, turn), false);
  }
});

test('captures conflict text independently and restores saved turns without overwriting the draft', () => {
  const failed = {prompt: 'Failed prompt', stream: 'Unsaved answer'};
  const conflict = captureConflict(failed, 'Later draft');
  assert.ok(conflict.conflict);
  assert.deepEqual(conflict.recovery, {prompt: 'Failed prompt', answer: 'Unsaved answer', draft: 'Later draft'});
  const saved = {messages: exchange('committed'), revision: 'b'.repeat(64), language: 'en', updated: '2026-12-17T01:00:00Z'};
  const chat = {turns: [failed], draft: 'Later draft', ...conflict, ...restoreSavedChat(saved)};
  assert.equal(chat.conflict, '');
  assert.equal(chat.revision, saved.revision);
  assert.equal(chat.turns[0].prompt, 'committed');
  assert.equal(chat.draft, 'Later draft');
  assert.strictEqual(chat.recovery, conflict.recovery);
});

test('reconciles only a newly saved latest pair with the same turn id and prompt', () => {
  const turn = {id: 'live-id', prompt: 'latest', historyAnswer: 'old cutoff'};
  const saved = {revision: 'b'.repeat(64), messages: [...exchange('old'), ...exchange('latest')]};
  saved.messages[2].turn = turn.id;
  const previousRevision = 'a'.repeat(64);
  assert.equal(matchingSavedTurn(saved, turn, previousRevision).answer, 'answer');
  assert.equal(matchingSavedTurn(saved, turn, saved.revision), undefined);
  assert.equal(matchingSavedTurn(saved, {...turn, id: undefined}, previousRevision), undefined);
  assert.equal(matchingSavedTurn(saved, {...turn, id: 'wrong'}, previousRevision), undefined);
  assert.equal(matchingSavedTurn(saved, {...turn, prompt: 'wrong'}, previousRevision), undefined);
  assert.equal(matchingSavedTurn({...saved, messages: [...saved.messages, ...exchange('later')]}, turn, previousRevision), undefined);
});

test('a turn saved and then followed by another tab is behind, not retryable', () => {
  const turn = {id: 'live-id', prompt: 'latest'};
  const saved = {messages: [...exchange('old'), ...exchange('latest'), ...exchange('later')]};
  saved.messages[2].turn = turn.id;
  assert.equal(savedTurnIsBehind(saved, turn), true);
  assert.equal(savedTurnIsBehind({messages: saved.messages.slice(0, 4)}, turn), false);
  assert.equal(savedTurnIsBehind(saved, {...turn, id: 'other'}), false);
  assert.equal(savedTurnIsBehind(saved, {...turn, id: undefined}), false);
});

test('a conflict keeps a stopped answer and an earlier recovered exchange', () => {
  const stopped = {prompt: 'second', answer: 'kept part', stream: '', unsaved: 'tail'};
  const first = captureConflict({prompt: 'first', answer: '', stream: '', unsaved: 'one'}, 'd');
  const again = captureConflict(stopped, 'd2', first.recovery);
  assert.equal(again.recovery.answer, 'one\n\nkept part\ntail');
  assert.equal(again.recovery.prompt, 'first\n\nsecond');
  assert.equal(again.recovery.draft, 'd2');
});

test('a conflict also keeps an earlier stopped turn and does not repeat recovered text', () => {
  const stopped = {prompt: 'one', answer: 'cut', stream: '', unsaved: ''};
  const failed = {prompt: 'two', answer: '', stream: 'live', unsaved: ''};
  const first = captureConflict(failed, 'd', null, [stopped, failed]);
  assert.equal(first.recovery.prompt, 'one\n\ntwo');
  assert.equal(first.recovery.answer, 'cut\n\nlive');
  const again = captureConflict(failed, 'd', first.recovery, [stopped, failed]);
  assert.deepEqual(again.recovery, first.recovery);
});
