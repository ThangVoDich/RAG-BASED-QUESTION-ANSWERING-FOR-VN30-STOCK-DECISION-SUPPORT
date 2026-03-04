export type SSEEvent =
  | { event: "stage"; data: any }
  | { event: "log"; data: any }
  | { event: "result"; data: any }
  | { event: "error"; data: any }
  | { event: "message"; data: any };

function tryJson(s: string): any {
  try {
    return JSON.parse(s);
  } catch {
    return s;
  }
}

/**
 * Parse SSE from a POST fetch ReadableStream.
 * Server should stream chunks separated by blank line "\n\n"
 * Example:
 *   event: stage
 *   data: {"stage":"routing"}
 *
 *   event: result
 *   data: {"answer":"...", "sources":[...]}
 */
export async function postSSE(
  url: string,
  body: any,
  onEvent: (ev: SSEEvent) => void,
  signal?: AbortSignal
) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => "");
    throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    // messages separated by a blank line
    let idx: number;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const raw = buffer.slice(0, idx).trim();
      buffer = buffer.slice(idx + 2);

      if (!raw) continue;

      let eventName = "message";
      let dataStr = "";

      for (const line of raw.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }

      onEvent({
        event: eventName as any,
        data: tryJson(dataStr),
      });
    }
  }
}