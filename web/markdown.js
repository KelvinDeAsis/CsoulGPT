'use strict';

const CsoulMarkdown = (() => {
  const fencePattern = /^(`{3,})([^`]*)$/;
  const headingPattern = /^(#{1,6})(?:[ \t]+(.*)|$)/;
  const rulePattern = /^(?:-[ \t]*){3,}$|^(?:\*[ \t]*){3,}$|^(?:_[ \t]*){3,}$/;
  const quotePattern = /^>(?:[ \t]|$)/;
  const itemPattern = /^(?:(\d+)[.)]|[-*+•])[ \t]+(.*)$/;
  const httpPrefix = /^https?:\/\//i;
  const wordCharacter = /[\p{L}\p{N}]/u;
  // Scripts written without spaces, where an address may follow a word directly.
  const unspacedScript = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
  const bareStop = /[\s<>。，．、！？；：「」『』（）【】《》〈〉〔〕［］｛｝“”‘’…]/u;
  const trailingPunctuation = /[.,:;!?'""]/;
  const maxUrlLength = 2048;
  const maxTableColumns = 1000;
  const maxTableCells = 20000;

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

  function normalizeUrl(raw) {
    // Any user part, even an empty one before "@", keeps the address as text.
    if (raw.length > maxUrlLength || !/^https?:\/\/[^/?#@]+(?:[/?#]|$)/i.test(raw) || /[\s\p{Cc}\\]/u.test(raw)) return null;
    try {
      const url = new URL(raw);
      if ((url.protocol === 'http:' || url.protocol === 'https:') && url.hostname && !url.username && !url.password) {
        return url.href;
      }
    } catch {
      return null;
    }
    return null;
  }

  function previousCharacter(text, index) {
    const unit = text.charCodeAt(index - 1);
    return unit >= 0xdc00 && unit <= 0xdfff ? text.slice(Math.max(0, index - 2), index) : text[index - 1] ?? '';
  }

  function urlCanStart(before) {
    return !wordCharacter.test(before) || unspacedScript.test(before);
  }

  function indexCodeSpans(text) {
    const spans = new Map();
    if (!text.includes('`')) return spans;
    const next = new Map();
    // Scan backward so even an unmatched opener needs only one lookup.
    let end = text.length;
    while (end) {
      if (text[end - 1] !== '`') {
        if (text[--end] === '\n') next.clear();
        continue;
      }
      let start = end - 1;
      while (text[start - 1] === '`') start--;
      let slashStart = start;
      while (text[slashStart - 1] === '\\') slashStart--;
      const opener = start + (start - slashStart) % 2;
      const size = end - opener;
      const closing = next.get(size);
      if (closing !== undefined) spans.set(opener, {contentStart: end, closing, end: closing + size});
      next.set(end - start, start);
      end = slashStart;
    }
    return spans;
  }

  function indexLinkLabels(text, codeSpans) {
    const labels = new Map();
    if (!text.includes('](')) return labels;
    const tokens = /\\[\\`[\]]|`+|[[\]]/g;
    const stack = [];
    let match;
    while ((match = tokens.exec(text))) {
      const span = codeSpans.get(match.index);
      if (span) tokens.lastIndex = span.end;
      else if (match[0] === '[') stack.push(match.index);
      else if (match[0] === ']' && stack.length) {
        const open = stack.pop();
        if (text[tokens.lastIndex] === '(') labels.set(open, match.index);
      }
    }
    return labels;
  }

  function indexParentheses(text) {
    const pairs = new Map();
    const stack = [];
    for (const match of text.matchAll(/[()]/g)) {
      if (match[0] === '(') stack.push(match.index);
      else if (stack.length) pairs.set(stack.pop(), match.index);
    }
    return pairs;
  }

  const destinationPattern = /<[^<>]*>|(?:[^\s()<>"]|\([^()\s<>]*\))*/y;
  const titlePattern = /\s+"[^"]*"\s*(?=\))/y;

  function readDestination(text, start) {
    destinationPattern.lastIndex = start;
    const raw = destinationPattern.exec(text)[0];
    let end = start + raw.length;
    if (text[end] !== ')') {
      titlePattern.lastIndex = end;
      const title = titlePattern.exec(text);
      if (!title) return null;
      end += title[0].length;
    }
    const url = raw.startsWith('<') ? raw.slice(1, -1) : raw;
    return {end: end + 1, href: normalizeUrl(url)};
  }

  function bareUrlEnd(text, start, prefixLength, openers, codeSpans) {
    const minimum = start + prefixLength;
    let end = minimum;
    let depth = 0;
    let lastBalanced = -1;
    while (end < text.length && !bareStop.test(text[end]) && !codeSpans.has(end)) {
      if (text[end] === '(') depth++;
      else if (text[end] === ')' && depth) {
        depth--;
        lastBalanced = end;
      }
      end++;
    }
    while (end > minimum) {
      const last = text[end - 1];
      if (trailingPunctuation.test(last) || (last === ')' && end - 1 > lastBalanced)) end--;
      else if (openers[last]) {
        let startMarker = end - 1;
        while (startMarker > minimum && text[startMarker - 1] === last) startMarker--;
        if (end - startMarker > 3) break;
        end = startMarker;
      } else break;
    }
    return end;
  }

  function parseInline(text, allowLinks = true) {
    const tokenPattern = /\\[\\*_`[\]]|`+|\*+|_+|!?\[|<|https?:\/\//gi;
    const anglePattern = /<(?:https?:\/\/[^<>]*|\/?[a-z][^<>\n]*)>/iy;
    const codeSpans = indexCodeSpans(text);
    const labels = allowLinks ? indexLinkLabels(text, codeSpans) : null;
    let parentheses;
    const frames = [{runs: []}];
    const openers = {'*': 0, '_': 0};
    let offset = 0;
    let match;
    while ((match = tokenPattern.exec(text))) {
      const token = match[0];
      const marker = token[0];
      let runs = frames.at(-1).runs;
      addText(runs, text.slice(offset, match.index));
      offset = tokenPattern.lastIndex;
      if (marker === '\\') {
        addText(runs, token[1]);
      } else if (marker === '`' && codeSpans.has(match.index)) {
        const span = codeSpans.get(match.index);
        runs.push({type: 'code', text: text.slice(span.contentStart, span.closing)});
        offset = tokenPattern.lastIndex = span.end;
      } else if (labels && (marker === '[' || marker === '!') && labels.has(offset - 1)) {
        const labelEnd = labels.get(offset - 1);
        const destination = readDestination(text, labelEnd + 2);
        if (destination?.href) {
          const label = text.slice(offset, labelEnd);
          const children = marker === '!' ? [{type: 'text', text: 'Image: ' + (label || destination.href)}] :
            parseInline(label, false);
          runs.push({type: 'link', href: destination.href, children});
          offset = tokenPattern.lastIndex = destination.end;
        } else {
          // A rejected destination must conceal its label and URL from autolinking.
          const closing = destination ? destination.end - 1 :
            (parentheses ??= indexParentheses(text)).get(labelEnd + 1);
          if (closing !== undefined) offset = tokenPattern.lastIndex = closing + 1;
          addText(runs, text.slice(match.index, offset));
        }
      } else if (marker === '<') {
        anglePattern.lastIndex = match.index;
        const angle = anglePattern.exec(text)?.[0];
        if (!angle) addText(runs, token);
        else {
          const raw = angle.slice(1, -1);
          const href = allowLinks && normalizeUrl(raw);
          if (href) runs.push({type: 'link', href, children: [{type: 'text', text: raw}]});
          else addText(runs, angle);
          offset = tokenPattern.lastIndex = match.index + angle.length;
        }
      } else if (allowLinks && httpPrefix.test(token) && urlCanStart(previousCharacter(text, match.index))) {
        offset = tokenPattern.lastIndex = bareUrlEnd(text, match.index, token.length, openers, codeSpans);
        const raw = text.slice(match.index, offset);
        const href = normalizeUrl(raw);
        if (href) runs.push({type: 'link', href, children: [{type: 'text', text: raw}]});
        else addText(runs, raw);
      } else if ((marker === '*' || marker === '_') && token.length <= 3) {
        const before = previousCharacter(text, match.index);
        const after = text[offset] ?? '';
        const inWord = marker === '_' && wordCharacter.test(before) && wordCharacter.test(after);
        const canOpen = !inWord && after && !/\s/.test(after);
        const canClose = !inWord && before && !/\s/.test(before);
        let count = token.length;
        while (canClose && count) {
          const opener = openers[marker];
          if (!opener) break;
          const frame = frames[opener];
          // Delimiters still open inside a closing span are literal text.
          const unmatchedFrames = frames.splice(opener + 1);
          for (let i = unmatchedFrames.length - 1; i >= 0; i--) {
            const unmatched = unmatchedFrames[i];
            openers[unmatched.marker] = unmatched.previous;
          }
          for (const unmatched of unmatchedFrames) {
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
            openers[marker] = frame.previous;
            frames.at(-1).runs.push(wrapped);
          }
        }
        runs = frames.at(-1).runs;
        if (count && canOpen) {
          frames.push({marker, count, runs: [], previous: openers[marker]});
          openers[marker] = frames.length - 1;
        }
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

  function splitTableRow(line, limit) {
    const text = line.trim();
    if (!text.includes('|')) return null;
    const spans = indexCodeSpans(text);
    const cells = [];
    let start = 0;
    let slashes = 0;
    let hasSeparator = false;
    for (let index = 0; index < text.length; index++) {
      const span = spans.get(index);
      if (span) index = span.end - 1;
      else if (text[index] === '\\') {
        slashes++;
        continue;
      } else if (text[index] === '|' && slashes % 2 === 0) {
        hasSeparator = true;
        if (index && cells.length < limit) cells.push(text.slice(start, index).trim());
        start = index + 1;
        if (cells.length === limit) break;
      }
      slashes = 0;
    }
    if (!hasSeparator) return null;
    if (cells.length < limit && (start < text.length || !cells.length)) cells.push(text.slice(start).trim());
    return cells;
  }

  function tableStart(header, delimiter) {
    if (!delimiter || !/^[ \t|:-]+$/.test(delimiter) || !delimiter.includes('|') || startsBlock(header)) return null;
    const cells = splitTableRow(header, maxTableColumns + 1);
    if (!cells || cells.length > maxTableColumns) return null;
    const separators = splitTableRow(delimiter, cells.length + 1);
    if (separators.length !== cells.length || !separators.every(cell => /^:?-+:?$/.test(cell))) return null;
    const align = separators.map(cell => cell.startsWith(':') ? (cell.endsWith(':') ? 'center' : 'left') :
      (cell.endsWith(':') ? 'right' : null));
    return {cells, align};
  }

  function parseCell(cell) {
    return parseInline(cell.replace(/\\+\|?/g, token =>
      token.endsWith('|') && token.length % 2 === 0 ? token.slice(1) : token));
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
          const firstLine = next[2];
          index++;
          const firstTable = index < lines.length && indentation(lines[index]) >= childIndent &&
            tableStart(firstLine, lines[index]);
          const itemLines = firstTable ? [] : [firstLine];
          while (!firstTable && index < lines.length && indentation(lines[index]) >= childIndent &&
                 lines[index].trim() && !startsBlock(lines[index].trimStart()) &&
                 !tableStart(lines[index].trimStart(), lines[index + 1])) {
            itemLines.push(lines[index++].trimStart());
          }
          const start = index;
          while (index < lines.length && (!lines[index].trim() || indentation(lines[index]) >= childIndent)) {
            index++;
          }
          const children = lines.slice(start, index);
          if (firstTable) children.unshift(firstLine);
          items.push({inline: parseInline(itemLines.join('\n')), children: parseBlocks(children, true, depth + 1)});
          const nextLine = lines[index];
          next = nextLine !== undefined && indentation(nextLine) >= indent ? listMarker(nextLine.trimStart()) : null;
        }
        blocks.push({type: 'list', ordered, start: ordered ? Number(marker[1]) : 1, items});
      } else {
        const table = tableStart(text, lines[index + 1]);
        if (table) {
          const columns = table.cells.length;
          const maxRows = Math.floor(maxTableCells / columns) - 1;
          const rows = [];
          index += 2;
          while (rows.length < maxRows && index < lines.length) {
            const current = lines[index].trimStart();
            if (!current || startsBlock(current) || tableStart(current, lines[index + 1])) break;
            const cells = splitTableRow(current, columns);
            if (!cells) break;
            rows.push(Array.from({length: columns}, (_, column) => parseCell(cells[column] ?? '')));
            index++;
          }
          blocks.push({type: 'table', align: table.align, header: table.cells.map(parseCell), rows});
          continue;
        }
        const paragraph = [];
        do {
          paragraph.push(insideItem ? lines[index].trimStart() : lines[index]);
          index++;
        } while (index < lines.length && lines[index].trim() && !startsBlock(lines[index].trimStart()) &&
                 !tableStart(lines[index].trimStart(), lines[index + 1]));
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
