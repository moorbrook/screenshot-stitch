// Runs inside Chromium. Range rectangles follow actual wrapping, including
// preformatted text. Inline descendants share their block's visual line.
export function renderedItems(fixedOnly: boolean) {
  type Box = { left: number; top: number; right: number; bottom: number };
  const groups = new Map<Element, { text: string; box: Box; fixed: string | null }[]>();
  const boxOf = (r: DOMRect): Box => ({
    left: r.left + scrollX, top: r.top + scrollY,
    right: r.right + scrollX, bottom: r.bottom + scrollY,
  });
  const meter = document.createElement("canvas").getContext("2d");
  const spaceWidth = (style: CSSStyleDeclaration): number => {
    if (!meter) return parseFloat(style.fontSize) / 4;
    meter.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    return meter.measureText(" ").width;
  };
  function marker(block: Element): string {
    if (!(block instanceof HTMLLIElement)) return "";
    const style = getComputedStyle(block);
    if (style.display !== "list-item" || style.listStyleImage !== "none") return "";
    const content = getComputedStyle(block, "::marker").content;
    if (content.startsWith('"') && content.endsWith('"')) return content.slice(1, -1);
    if (content !== "normal") return "";
    switch (style.listStyleType) {
      case "disc": return "•";
      case "circle": return "◦";
      case "square": return "▪";
      case "decimal": {
        const list = block.parentElement;
        if (!(list instanceof HTMLOListElement)) return "";
        const items = [...list.children].filter(el => el instanceof HTMLLIElement);
        const step = list.reversed ? -1 : 1;
        let value = list.reversed && !list.hasAttribute("start") ? items.length : list.start;
        for (const item of items) {
          if (item.hasAttribute("value")) value = item.value;
          if (item === block) return `${value}.`;
          value += step;
        }
      }
    }
    return "";
  }
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const el = node.parentElement;
    if (!el || !node.textContent) continue;
    const fixed = el.closest("[data-fixed]")?.getAttribute("data-fixed") ?? null;
    if ((fixed !== null) !== fixedOnly) continue;
    if (!el.checkVisibility({ visibilityProperty: true, opacityProperty: true })) continue;
    const style = getComputedStyle(el);
    const transform = style.textTransform;
    let block = el;
    while (block.parentElement && ["inline", "contents"].includes(getComputedStyle(block).display)) block = block.parentElement;
    const lines = groups.get(block) ?? [];
    groups.set(block, lines);
    const range = document.createRange();
    let pos = 0;
    let firstVisible = true;
    for (const ch of node.textContent) {
      range.setStart(node, pos);
      pos += ch.length;
      range.setEnd(node, pos);
      const r = range.getBoundingClientRect();
      if (!r.width || !r.height) continue;
      const text = transform === "uppercase" ? ch.toUpperCase() : transform === "lowercase" ? ch.toLowerCase() : ch;
      const box = boxOf(r);
      const prev = lines.at(-1);
      const middle = (box.top + box.bottom) / 2;
      if (prev && prev.fixed === fixed && prev.box.top < middle && middle < prev.box.bottom) {
        if (firstVisible && /\S$/u.test(prev.text) && /\S/u.test(text) &&
            box.left - prev.box.right >= spaceWidth(style) * 0.75) prev.text += " ";
        prev.text += text;
        prev.box = { left: Math.min(prev.box.left, box.left), top: Math.min(prev.box.top, box.top),
          right: Math.max(prev.box.right, box.right), bottom: Math.max(prev.box.bottom, box.bottom) };
      } else {
        const label = lines.length ? "" : marker(block);
        if (label) {
          const fontSize = parseFloat(getComputedStyle(block, "::marker").fontSize);
          box.left -= Math.max(fontSize, spaceWidth(style) * (label.length + 1));
        }
        lines.push({ text: label ? `${label} ${text}` : text, box, fixed });
      }
      firstVisible = false;
    }
  }
  const blocks = [...document.querySelectorAll("img,canvas,svg:not(:has(text))")].flatMap(el => {
    const fixed = el.closest("[data-fixed]")?.getAttribute("data-fixed") ?? null;
    return (fixed !== null) === fixedOnly && el.checkVisibility({ visibilityProperty: true, opacityProperty: true })
      ? [{ kind: el.localName, fixed, box: boxOf(el.getBoundingClientRect()) }] : [];
  });
  return { lines: [...groups.values()].flat().filter(l => l.text.trim()), blocks };
}
