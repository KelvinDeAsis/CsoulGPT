'use strict';

const CsoulMarkdown = (() => {
  const fencePattern = /^(`{3,})([^`]*)$/;
  const headingPattern = /^(#{1,6})(?:[ \t]+(.*)|$)/;
  const rulePattern = /^(?:-[ \t]*){3,}$|^(?:\*[ \t]*){3,}$|^(?:_[ \t]*){3,}$/;
  const quotePattern = /^>(?:[ \t]|$)/;
  const itemPattern = /^(?:(\d+)[.)]|[-*+•])[ \t]+(.*)$/;

  function addText(runs, text) {
    if (!text) return;
    const last = runs.at(-1);
    if (last?.type === 'text') last.text += text;
    else runs.push({type: 'text', text});
  }

  function addRun(runs, run) {
    if (run.type === 'text') addText(runs, run.text);
    else runs.push(run);
  }

  function parseInline(text) {
    const tokenPattern = /!?\[[^\[\]\n]*\]\([^()\n]*\)|<\/?[A-Za-z][^<>\n]*>|\\[\\*_`]|`[^`\n]+`|`+|\*+|_+/g;
    const frames = [{runs: []}];
    let offset = 0;
    for (const match of text.matchAll(tokenPattern)) {
      const token = match[0];
      const marker = token[0];
      let runs = frames.at(-1).runs;
      addText(runs, text.slice(offset, match.index));
      offset = match.index + token.length;
      if (marker === '\\') {
        addText(runs, token[1]);
      } else if (marker === '`' && token.length > 2 && token[1] !== '`') {
        runs.push({type: 'code', text: token.slice(1, -1)});
      } else if ((marker === '*' || marker === '_') && token.length <= 3) {
        const before = text[match.index - 1] ?? '';
        const after = text[offset] ?? '';
        const inWord = marker === '_' && /[\p{L}\p{N}]/u.test(before) && /[\p{L}\p{N}]/u.test(after);
        const canOpen = !inWord && after && !/\s/.test(after);
        const canClose = !inWord && before && !/\s/.test(before);
        let count = token.length;
        while (canClose && count) {
          const opener = frames.findLastIndex(frame => frame.marker === marker);
          if (opener < 0) break;
          const frame = frames[opener];
          // Delimiters still open inside a closing span are literal text.
          for (const unmatched of frames.splice(opener + 1)) {
            addText(frame.runs, unmatched.marker.repeat(unmatched.count));
            for (const run of unmatched.runs) addRun(frame.runs, run);
          }
          const size = Math.min(count, frame.count);
          let wrapped = {type: size === 2 ? 'strong' : 'em', children: frame.runs};
          if (size === 3) wrapped = {type: 'strong', children: [wrapped]};
          frame.count -= size;
          count -= size;
          if (frame.count) frame.runs = [wrapped];
          else {
            frames.pop();
            frames.at(-1).runs.push(wrapped);
          }
        }
        runs = frames.at(-1).runs;
        if (count && canOpen) frames.push({marker, count, runs: []});
        else addText(runs, marker.repeat(count));
      } else {
        addText(runs, token);
      }
    }
    const runs = frames[0].runs;
    addText(frames.at(-1).runs, text.slice(offset));
    for (const frame of frames.slice(1)) {
      addText(runs, frame.marker.repeat(frame.count));
      for (const run of frame.runs) addRun(runs, run);
    }
    return runs;
  }

  function indentation(line) {
    return line.match(/^[ \t]*/)[0].replace(/\t/g, '    ').length;
  }

  function stripIndent(line, width) {
    let index = 0;
    while (width > 0 && (line[index] === ' ' || line[index] === '\t')) {
      width -= line[index++] === '\t' ? 4 : 1;
    }
    return ' '.repeat(Math.max(0, -width)) + line.slice(index);
  }

  function listMarker(text) {
    return rulePattern.test(text) ? null : text.match(itemPattern);
  }

  function startsBlock(text) {
    return fencePattern.test(text) || headingPattern.test(text) || rulePattern.test(text) ||
      quotePattern.test(text) || itemPattern.test(text);
  }

  // Deeper nesting than this stays as plain text, so a pathological reply cannot exhaust the stack.
  const maxDepth = 24;

  function parseBlocks(lines, insideItem = false, depth = 0) {
    if (depth > maxDepth) {
      const text = lines.map(line => line.trimStart()).join('\n').trim();
      return text ? [{type: 'paragraph', inline: [{type: 'text', text}]}] : [];
    }
    const blocks = [];
    let index = 0;
    while (index < lines.length) {
      const line = lines[index];
      const text = line.trimStart();
      const fence = text.match(fencePattern);
      const heading = text.match(headingPattern);
      const marker = listMarker(text);
      if (!text) {
        index++;
      } else if (fence) {
        const indent = indentation(line);
        const closing = new RegExp('^`{' + fence[1].length + ',}[ \\t]*$');
        const code = [];
        index++;
        while (index < lines.length && !closing.test(lines[index].trimStart())) {
          code.push(stripIndent(lines[index++], indent));
        }
        if (index < lines.length) index++;
        blocks.push({type: 'code', text: code.join('\n'), lang: fence[2].trim().split(/\s+/, 1)[0]});
      } else if (heading) {
        const title = (heading[2] ?? '').replace(/(?:^|[ \t]+)#+[ \t]*$/, '');
        blocks.push({type: 'heading', level: heading[1].length, inline: parseInline(title)});
        index++;
      } else if (rulePattern.test(text)) {
        blocks.push({type: 'hr'});
        index++;
      } else if (quotePattern.test(text)) {
        const quote = [];
        while (index < lines.length && quotePattern.test(lines[index].trimStart())) {
          quote.push(lines[index++].trimStart().replace(quotePattern, ''));
        }
        blocks.push({type: 'quote', blocks: parseBlocks(quote, false, depth + 1)});
      } else if (marker) {
        const indent = indentation(line);
        const ordered = marker[1] !== undefined;
        const items = [];
        let next = marker;
        while (next && (next[1] !== undefined) === ordered) {
          const childIndent = indentation(lines[index]) + 2;
          const itemLines = [next[2]];
          index++;
          while (index < lines.length && indentation(lines[index]) >= childIndent &&
                 lines[index].trim() && !startsBlock(lines[index].trimStart())) {
            itemLines.push(lines[index++].trimStart());
          }
          const start = index;
          while (index < lines.length && (!lines[index].trim() || indentation(lines[index]) >= childIndent)) {
            index++;
          }
          items.push({inline: parseInline(itemLines.join('\n')), children: parseBlocks(lines.slice(start, index), true, depth + 1)});
          const nextLine = lines[index];
          next = nextLine !== undefined && indentation(nextLine) >= indent ? listMarker(nextLine.trimStart()) : null;
        }
        blocks.push({type: 'list', ordered, start: ordered ? Number(marker[1]) : 1, items});
      } else {
        const paragraph = [];
        do {
          paragraph.push(insideItem ? lines[index].trimStart() : lines[index]);
          index++;
        } while (index < lines.length && lines[index].trim() && !startsBlock(lines[index].trimStart()));
        blocks.push({type: 'paragraph', inline: parseInline(paragraph.join('\n'))});
      }
    }
    return blocks;
  }

  function parseReply(text) {
    return parseBlocks(text.split(/\r\n?|\n/));
  }

  return {parseReply};
})();

if (typeof module !== 'undefined') module.exports = CsoulMarkdown;
else window.CsoulMarkdown = CsoulMarkdown;
