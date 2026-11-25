// Runs inside Chromium. Range rectangles follow actual wrapping, including
// preformatted text. Inline descendants share their block's visual line.
export function renderedItems(fixedOnly: boolean) {
  type Box = { left: number; top: number; right: number; bottom: number };
  const groups = new Map<Element, { text: string; box: Box; fixed: string | null }[]>();
  const boxOf = (r: DOMRect): Box => ({
    left: r.left + scrollX, top: r.top + scrollY,
    right: r.right + scrollX, bottom: r.bottom + scrollY,
  });
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const el = node.parentElement;
    if (!el || !node.textContent) continue;
    const fixed = el.closest("[data-fixed]")?.getAttribute("data-fixed") ?? null;
    if ((fixed !== null) !== fixedOnly) continue;
    if (!el.checkVisibility({ visibilityProperty: true, opacityProperty: true })) continue;
    const transform = getComputedStyle(el).textTransform;
    let block = el;
    while (block.parentElement && ["inline", "contents"].includes(getComputedStyle(block).display)) block = block.parentElement;
    const lines = groups.get(block) ?? [];
    groups.set(block, lines);
    const range = document.createRange();
    let pos = 0;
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
        prev.text += text;
        prev.box = { left: Math.min(prev.box.left, box.left), top: Math.min(prev.box.top, box.top),
          right: Math.max(prev.box.right, box.right), bottom: Math.max(prev.box.bottom, box.bottom) };
      } else lines.push({ text, box, fixed });
    }
  }
  const blocks = [...document.querySelectorAll("img,canvas,svg:not(:has(text))")].flatMap(el => {
    const fixed = el.closest("[data-fixed]")?.getAttribute("data-fixed") ?? null;
    return (fixed !== null) === fixedOnly && el.checkVisibility({ visibilityProperty: true, opacityProperty: true })
      ? [{ kind: el.localName, fixed, box: boxOf(el.getBoundingClientRect()) }] : [];
  });
  return { lines: [...groups.values()].flat().filter(l => l.text.trim()), blocks };
}
