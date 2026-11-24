// A minimal Chrome DevTools Protocol client over Bun's WebSocket: launches a
// headless browser with its own profile and drives one tab.
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

// Google Chrome on macOS, Chromium elsewhere; CHROME overrides both.
const chrome =
  process.env.CHROME ??
  (process.platform === "darwin" ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" : "/usr/bin/chromium");

/** The longest one DevTools command may take (a full-page capture is the slowest). */
const COMMAND_MS = 60_000;

type Reply = { id?: number; result?: Record<string, unknown>; error?: { message: string } };

export type Browser = {
  call(method: string, params?: Record<string, unknown>): Promise<Record<string, unknown>>;
  evaluate(expression: string): Promise<unknown>;
  number(expression: string): Promise<number>;
  capture(params: Record<string, unknown>, file: string): Promise<void>;
  settle(): Promise<void>;
  close(): void;
};

export async function launch(scrollbars: boolean): Promise<Browser> {
  const profile = mkdtempSync(join(tmpdir(), "stitch-chrome-"));
  const flags = ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run"];
  if (!scrollbars) flags.push("--hide-scrollbars");
  const proc = Bun.spawn([chrome, ...flags, "about:blank"], { stdout: "ignore", stderr: "ignore" });
  const close = () => {
    proc.kill();
    rmSync(profile, { recursive: true, force: true });
  };
  process.on("exit", close);
  let port = "";
  for (let i = 0; i < 100 && port === ""; i++) {
    const file = join(profile, "DevToolsActivePort");
    if (existsSync(file)) port = readFileSync(file, "utf8").split("\n")[0] ?? "";
    if (port === "") await Bun.sleep(100);
  }
  if (port === "") throw new Error("Chrome did not start");
  let tab: unknown;
  try {
    const signal = AbortSignal.timeout(COMMAND_MS);
    tab = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT", signal })).json();
  } catch (e) {
    close();
    throw e;
  }
  if (typeof tab !== "object" || tab === null || !("webSocketDebuggerUrl" in tab) || typeof tab.webSocketDebuggerUrl !== "string")
    throw new Error("no debugger URL");
  const socket = new WebSocket(tab.webSocketDebuggerUrl);
  try {
    await new Promise((ok, fail) => {
      const timer = setTimeout(() => fail(new Error("DevTools connection timed out")), COMMAND_MS);
      socket.addEventListener("open", () => (clearTimeout(timer), ok(undefined)), { once: true });
      socket.addEventListener("error", () => (clearTimeout(timer), fail(new Error("DevTools connection failed"))), { once: true });
      socket.addEventListener("close", () => (clearTimeout(timer), fail(new Error("DevTools connection closed"))), { once: true });
    });
  } catch (e) {
    socket.close();
    close();
    throw e;
  }
  let next = 0;
  // Each command settles on its reply, on the socket closing, or after
  // COMMAND_MS, so a lost tab cannot hang a capture.
  const waiting = new Map<number, { ok: (r: Reply) => void; fail: (e: Error) => void }>();
  socket.addEventListener("message", (m) => {
    const reply: Reply = JSON.parse(String(m.data));
    if (reply.id !== undefined) waiting.get(reply.id)?.ok(reply);
  });
  socket.addEventListener("close", () => {
    for (const w of waiting.values()) w.fail(new Error("DevTools connection closed"));
    waiting.clear();
  });
  const call = async (method: string, params: Record<string, unknown> = {}) => {
    const id = ++next;
    const reply = await new Promise<Reply>((ok, fail) => {
      const timer = setTimeout(() => fail(new Error(`${method} timed out`)), COMMAND_MS);
      waiting.set(id, {
        ok: (r) => (clearTimeout(timer), ok(r)),
        fail: (e) => (clearTimeout(timer), fail(e)),
      });
      socket.send(JSON.stringify({ id, method, params }));
    }).finally(() => waiting.delete(id));
    if (reply.error) throw new Error(`${method}: ${reply.error.message}`);
    return reply.result ?? {};
  };
  const evaluate = async (expression: string) => {
    const r = await call("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    const value = r.result;
    return typeof value === "object" && value !== null && "value" in value ? value.value : undefined;
  };
  return {
    call,
    evaluate,
    async number(expression) {
      const v = Number(await evaluate(expression));
      if (!Number.isFinite(v)) throw new Error(`${expression} is not a number`);
      return v;
    },
    async capture(params, file) {
      const r = await call("Page.captureScreenshot", { format: "png", ...params });
      if (typeof r.data !== "string") throw new Error("no screenshot data");
      writeFileSync(file, Buffer.from(r.data, "base64"));
    },
    async settle() {
      await evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 150))))");
    },
    close() {
      socket.close();
      close();
    },
  };
}
