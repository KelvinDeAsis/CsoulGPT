'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {parseReply} = require('./markdown.js');
const {buildRequestBody, clipTitle} = require('./chat.js');

const text = text => ({type: 'text', text});
const code = text => ({type: 'code', text});
const strong = (...children) => ({type: 'strong', children});
const em = (...children) => ({type: 'em', children});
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

test('leaves links, images, tables, and HTML in text', () => {
  const value = '[link](/path) ![image](/img) <b>HTML</b>\n| A | B |\n| --- | --- |';
  assert.deepEqual(parseReply(value), [paragraph(text(value))]);
});

const exchange = value => [{role: 'user', content: value}, {role: 'assistant', content: 'answer'}];

test('drops the oldest whole exchange using serialized UTF-8 bytes', () => {
  const latest = exchange('😀'.repeat(15000));
  const older = exchange('😀'.repeat(51000));
  const request = {prompt: 'current', history: [...older, ...latest], partial: 'keep me', language: 'en'};
  const body = buildRequestBody(request);
  assert.deepEqual(JSON.parse(body), {...request, history: latest});
  assert.equal(request.history.length, 4);
  assert.ok(new TextEncoder().encode(body).length <= 256 * 1024);
});

test('retains a large prompt and partial after dropping all history', () => {
  const request = {prompt: 'x'.repeat(300000), history: exchange('old'), partial: 'keep me', language: 'en'};
  assert.deepEqual(JSON.parse(buildRequestBody(request)), {...request, history: []});
});

test('throws the local message when serialized prompt and partial exceed 1 MB', () => {
  const request = {prompt: '😀'.repeat(249999), history: exchange('old'), partial: 'keep me', language: 'en'};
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
