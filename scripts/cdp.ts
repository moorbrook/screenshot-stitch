// A minimal Chrome DevTools Protocol client over Bun's WebSocket: launches a
// headless browser with its own profile and drives one tab.
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

// Google Chrome on macOS, Chromium elsewhere; CHROME overrides both.
const chrome =
  process.env.CHROME ??
  (process.platform === "darwin" ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" : "/usr/bin/chromium");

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
  const tab: unknown = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
  if (typeof tab !== "object" || tab === null || !("webSocketDebuggerUrl" in tab) || typeof tab.webSocketDebuggerUrl !== "string")
    throw new Error("no debugger URL");
  const socket = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((ok) => socket.addEventListener("open", ok, { once: true }));
  let next = 0;
  const waiting = new Map<number, (r: Reply) => void>();
  socket.addEventListener("message", (m) => {
    const reply: Reply = JSON.parse(String(m.data));
    if (reply.id !== undefined) waiting.get(reply.id)?.(reply);
  });
  const call = async (method: string, params: Record<string, unknown> = {}) => {
    const id = ++next;
    const reply = await new Promise<Reply>((ok) => {
      waiting.set(id, ok);
      socket.send(JSON.stringify({ id, method, params }));
    });
    waiting.delete(id);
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
